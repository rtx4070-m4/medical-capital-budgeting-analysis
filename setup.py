from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="da-vinci-capital-budgeting",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Capital budgeting analysis for da Vinci Surgical Robot investment",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/da-vinci-capital-budgeting",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Healthcare Industry",
        "Topic :: Office/Business :: Financial",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "davinci-analyze=src.main:main",
        ],
    },
)
