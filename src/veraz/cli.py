"""Command line: veraz [open] | fix | analyse | download."""

import argparse
import json
import sys
import threading
import webbrowser
from pathlib import Path

from veraz.weights import MODELS, WeightsError, download, is_installed


def _bar(label: str, done: float) -> None:
    filled = round(done * 30)
    print(f"\r{label} [{'#' * filled}{'.' * (30 - filled)}] {done:4.0%}", end="", file=sys.stderr, flush=True)


def _download(_: argparse.Namespace) -> int:
    for name, spec in MODELS.items():
        path = download(name, lambda done, label=spec.filename: _bar(label, done))  # type: ignore[misc]
        print(f"\r{path.name}: listo y verificado{' ' * 40}")
    return 0


def _analyse(arguments: argparse.Namespace) -> int:
    from veraz.photo import read_photo
    from veraz.pipeline import analyse
    from veraz.report import describe_analysis

    print(json.dumps(describe_analysis(analyse(read_photo(arguments.input.read_bytes()))), indent=2))
    return 0


def _fix(arguments: argparse.Namespace) -> int:
    from veraz.photo import read_mask, read_photo
    from veraz.pipeline import Options, restore
    from veraz.report import describe, difference_png, result_png

    options = Options(
        noise=arguments.noise,
        jpeg=not arguments.keep_jpeg,
        rebuild=arguments.rebuild,
        invented=arguments.invented,
        faces=not arguments.no_faces,
        scale=arguments.scale,
        blur=arguments.blur,
        engine=arguments.engine,
    )
    output: Path = arguments.output or arguments.input.with_name(f"{arguments.input.stem}_veraz.png")
    if output.suffix.lower() != ".png":
        raise ValueError("el resultado se guarda en PNG, que no pierde datos; usa un nombre terminado en .png")
    if output.resolve() == arguments.input.resolve():
        raise ValueError("el resultado no puede reemplazar al original")
    photo = read_photo(arguments.input.read_bytes())
    mask = read_mask(arguments.mask.read_bytes(), photo) if arguments.mask else None
    result = restore(photo, options, mask, lambda done: _bar(arguments.input.name, done))
    print(file=sys.stderr)
    output.write_bytes(result_png(result))
    if arguments.report:
        output.with_suffix(".json").write_text(
            json.dumps(describe(result), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        output.with_name(f"{output.stem}_difference.png").write_bytes(difference_png(result))
    print(", ".join(result.steps) or "Nada que corregir: el resultado es igual al original")
    for check in result.checks:
        print(f"  {'bien  ' if check.passed else 'REVISA'} {check.name}: {check.value}")
    print(output)
    return 0


def _open(arguments: argparse.Namespace) -> int:
    import uvicorn

    from veraz.server import create_app

    for name in MODELS:
        if not is_installed(name):
            size = MODELS[name].size / 1_000_000
            print(f"Falta un modelo; se descarga una sola vez: {MODELS[name].filename} ({size:.0f} MB)")
            try:
                download(name, lambda done, label=name: _bar(label, done))  # type: ignore[misc]
            except (OSError, WeightsError) as error:
                print(f"\nNo se pudo descargar ({error}). Esa función no estará disponible.", file=sys.stderr)
            print(file=sys.stderr)

    url = f"http://127.0.0.1:{arguments.port}"
    if not arguments.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    print(f"Veraz está en {url}  (Ctrl+C para cerrar)")
    uvicorn.run(create_app(), host="127.0.0.1", port=arguments.port, log_level="warning")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veraz", description="Restauración de fotos que dice qué parte inventó."
    )
    commands = parser.add_subparsers(required=True, metavar="orden")

    open_ = commands.add_parser("open", help="abrir la interfaz en el navegador")
    open_.add_argument("--port", type=int, default=8765)
    open_.add_argument("--no-browser", action="store_true")
    open_.set_defaults(run=_open)

    fix = commands.add_parser("fix", help="restaurar una foto")
    fix.add_argument("input", type=Path)
    fix.add_argument("-o", "--output", type=Path)
    fix.add_argument("--noise", type=float, help="ruido que quitar, de 0 a 40 (por defecto, el medido)")
    fix.add_argument("--scale", type=int, choices=(1, 2, 4), default=1)
    fix.add_argument("--sharpen", dest="blur", type=float, default=0.0, help="nitidez, de 0.3 a 2 píxeles")
    fix.add_argument(
        "--rebuild", type=float, default=0.0, help="inventar el detalle que falta, de 1 (fino) a 4 (grueso)"
    )
    fix.add_argument("--invented", type=float, default=1.0, help="cuánto detalle generado conservar, de 0 a 1")
    fix.add_argument("--no-faces", action="store_true", help="al reconstruir, no tratar las caras aparte")
    fix.add_argument("--mask", type=Path, help="imagen con los daños que rellenar en blanco sobre negro")
    fix.add_argument("--engine", choices=("auto", "drunet", "ffdnet", "tv"), default="auto")
    fix.add_argument("--keep-jpeg", action="store_true", help="no reducir los artefactos JPEG")
    fix.add_argument("--report", action="store_true", help="guardar también el informe y la diferencia")
    fix.set_defaults(run=_fix)

    analyse = commands.add_parser("analyse", help="medir el ruido y la compresión de una foto")
    analyse.add_argument("input", type=Path)
    analyse.set_defaults(run=_analyse)

    commands.add_parser("download", help="descargar los modelos").set_defaults(run=_download)
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    try:
        return int(arguments.run(arguments))
    except (OSError, ValueError, WeightsError) as error:
        print(f"\nveraz: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
