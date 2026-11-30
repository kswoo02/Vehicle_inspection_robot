from glob import glob
from setuptools import setup

setup(
    name="vinsp_base",
    version="0.1.0",
    packages=["vinsp_base"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/vinsp_base"]),
                ("share/vinsp_base", ["package.xml"]),
                ("share/vinsp_base/launch", glob("launch/*.py")),
                ("share/vinsp_base/config", glob("config/*"))],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["wheel_odometry = vinsp_base.wheel_odometry:main",
                                    "cloud_merge = vinsp_base.cloud_merge:main"]},
)
