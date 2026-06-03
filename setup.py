from setuptools import setup, find_packages, Extension
from pathlib import Path

this_dir = Path(__file__).parent
long_description = (this_dir / "README.md").read_text(encoding="utf-8")

setup(
    name="rocm-infer",
    version="0.1.0",
    author="Kevin Royale",
    author_email="kevinroy75@gmail.com",
    description="Multi-Modal Inference Engine optimized for AMD GPUs via ROCm",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/kevinroy75/rocm-infer",
    project_urls={
        "Bug Tracker": "https://github.com/kevinroy75/rocm-infer/issues",
        "Documentation": "https://github.com/kevinroy75/rocm-infer/wiki",
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Hardware :: GPU",
    ],
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.4.0",
        "transformers>=4.40.0",
        "tokenizers>=0.19.0",
        "accelerate>=0.30.0",
        "safetensors>=0.4.0",
    ],
    extras_require={
        "quantization": [
            "bitsandbytes>=0.43.0",
            "auto-gptq>=0.7.0",
            "autoawq>=0.2.0",
        ],
        "serving": [
            "fastapi>=0.110.0",
            "uvicorn>=0.29.0",
        ],
        "dev": [
            "pytest>=8.0.0",
            "black>=24.0.0",
            "ruff>=0.4.0",
            "mypy>=1.9.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "rocm-infer=rocm_infer.generate:main",
        ],
    },
)
