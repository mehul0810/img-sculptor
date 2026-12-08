from setuptools import find_packages, setup

setup(
    name="img-sculptor",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    entry_points={"console_scripts": ["img-sculptor=img_sculptor.cli:main"]},
)
