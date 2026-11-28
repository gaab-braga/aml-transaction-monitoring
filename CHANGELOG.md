# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `src/features/leakage_safe.py`: features sem vazamento de dados (contagens aprendidas só no treino, janelas que só olham o passado, sem IDs nem timestamp).
- `scripts/train_leakfree.py`: treino com divisão temporal treino/validação/teste (70/10/20), calibração e limiar escolhidos na validação, SHAP refeito e comparação com o pipeline antigo.
- `artifacts/leakfree/`: previsões do teste, métricas e SHAP do modelo sem vazamento.
- `tests/test_leakage.py` (9 testes) e `tests/test_drift_reference.py` (3 testes).
- `AMLMonitor.set_reference`: drift medido por PSI contra a distribuição do treino.

### Changed
- `scripts/recompute_metrics.py` recalcula antes × depois, com e sem a cauda do teste.
- `artifacts/interpretability_report.json` substituído pelo SHAP do modelo sem vazamento.
- `artifacts/model_card.json` e README com as métricas novas.
- Aviso de vazamento no topo dos notebooks 03, 04 e 05.

### Fixed
- Vazamento de dados: contagens de grau, frequência de banco e estatísticas dos padrões de lavagem eram calculadas com a base inteira (inclusive o teste); `timestamp` e IDs de banco eram features; calibração e limiar eram ajustados no próprio teste.

## [1.0.0] - 2025-11-06

### Added
- Complete refactoring from notebooks to production code
- Clean architecture with `entrypoints/` and `src/` separation
- FastAPI REST API with endpoints: `/predict`, `/predict/batch`, `/health`
- CLI interface with Typer: `train`, `predict`, `evaluate`, `serve`
- Batch processing script for scheduled jobs
- Comprehensive test suite (37 tests) with pytest
- Docker containerization with `Dockerfile` and `docker-compose.yml`
- CI/CD pipelines with GitHub Actions
- Production monitoring service with metrics and alerting
- Complete documentation in `docs/` directory
- Configuration management via YAML

### Changed
- Migrated from notebook-based workflow to modular Python packages
- Replaced Flask API with FastAPI for better performance
- Consolidated scripts into `src/` modules and CLI commands
- Organized documentation into `docs/` structure

### Removed
- Legacy `api/` directory (moved to `_legacy/`)
- Legacy `scripts/` directory (moved to `_legacy/`)
- Duplicate code and configurations
- Unused cache and temporary files

### Implementation Details
- Temporal split (80/20) for time-series validation
- Model registry supporting XGBoost, LightGBM, Random Forest
- Feature engineering simplified for pre-aggregated data
- Centralized logging and configuration
- Health checks and monitoring endpoints

### Documentation
- Quick Start Guide
- Deployment Guide
- Commands Cheat Sheet
- Implementation Status Report
- Migration Guide from notebooks
- Full API documentation (auto-generated)

---

## Version History

- **1.0.0** (2025-11-06): Initial production-ready release
- **0.1.0** (2024-XX-XX): Notebook-based prototype

[Unreleased]: https://github.com/gaab-braga/AML_project/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/gaab-braga/AML_project/releases/tag/v1.0.0
