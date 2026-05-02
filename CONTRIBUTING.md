# Contributing

Contributions are welcome and appreciated.

## Ways to contribute

- **Test on other Blackwell GPUs** (RTX 5080, etc.) and report results
- **Report bugs** via GitHub Issues
- **Improve the Dockerfile** — smaller image size, faster builds, newer versions
- **Add examples** for common use cases

## Reporting a bug

Open a GitHub Issue and include:

1. Your GPU model
2. NVIDIA driver version (`nvidia-smi`)
3. Docker version (`docker --version`)
4. The exact error message
5. The command you ran

## Submitting a pull request

1. Fork the repo
2. Create a branch: `git checkout -b my-fix`
3. Make your changes
4. Test that `docker build .` completes successfully
5. Open a pull request with a clear description of what changed and why

## Versioning

The image tag follows `vllm-version-cuda-version`, e.g. `0.9.0.1-cu128`. When bumping vLLM or PyTorch versions, update both the Dockerfile and the README version table.
