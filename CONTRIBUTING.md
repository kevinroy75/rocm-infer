# Contributing to ROCm-Infer

Thank you for your interest in contributing to ROCm-Infer! This document provides guidelines for contributing.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/rocm-infer.git`
3. Create a virtual environment: `python -m venv venv && source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Install in development mode: `pip install -e ".[dev]"`

## Development Workflow

1. Create a feature branch: `git checkout -b feature/your-feature-name`
2. Make your changes
3. Run tests: `pytest tests/`
4. Run linting: `ruff check . && black --check .`
5. Run type checking: `mypy rocm_infer/`
6. Commit your changes: `git commit -m "feat: add your feature"`
7. Push to your fork: `git push origin feature/your-feature-name`
8. Open a Pull Request

## Priority Areas

### High Priority
1. **HIP kernel optimizations** for CDNA3 (MI300X) architecture
2. **Model support**: Gemma, Phi-3, Command R+, Jamba
3. **Benchmarking**: Different GPU configurations (MI210, MI250, MI300X)
4. **Documentation**: Tutorials, API docs, performance guides

### Medium Priority
1. FP8 quantization via ComposableKernel
2. MoE expert parallelism (DeepSeek V3, Mixtral)
3. Vision encoder HIP kernels (CLIP, SAM)
4. Serving API (OpenAI-compatible endpoint)

### Low Priority
1. Audio model support (Whisper, MusicGen)
2. Training fine-tuning loops
3. Model conversion utilities

## Code Style

- Python 3.10+ with type hints
- Follow PEP 8 (enforced by `black` and `ruff`)
- Docstrings: Google style
- Maximum line length: 100 characters

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_kernels.py

# Run with coverage
pytest --cov=rocm_infer tests/

# Run GPU-specific tests (requires AMD GPU)
pytest tests/ -k "gpu" --gpu
```

## Kernel Development

When developing HIP kernels:

1. Place kernel files in `rocm_infer/kernels/`
2. Include both forward and backward passes
3. Add Triton autotuning configurations
4. Test on multiple GPU architectures (MI210, MI250, MI300X)
5. Benchmark against existing implementations

## Pull Request Guidelines

1. One feature per PR
2. Include tests for new functionality
3. Update documentation if needed
4. Add performance benchmarks if applicable
5. Ensure CI passes

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

Open an issue or join our Discord community.
