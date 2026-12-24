# Changelog

Notable changes to Veraz. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-23

First release.

### Added

- **Faithful mode:** reduces noise, JPEG artifacts and slight blur, and enlarges ×2 or ×4, without contradicting the file. The guarantees are enforced after the model runs and checked in the report.
- **Rebuild mode:** draws the missing detail with Real-ESRGAN, redraws faces with GFPGAN and fills in the damage you mark. A view shows what was made up, and the PNG says so inside.
- Local web interface in Spanish, and a command line.
- Automatic download of the models, checked against fixed SHA-256 values.
- Installer for Windows; instructions for Linux and macOS.
- Benchmarks with a report.
