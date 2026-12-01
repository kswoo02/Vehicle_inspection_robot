import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'lynx_control'

setup(
    name=package_name,
    version='0.0.1',

    packages=find_packages(exclude=['test']),

    data_files=[
    (
        'share/ament_index/resource_index/packages',
        ['resource/' + package_name]
    ),
    (
        'share/' + package_name,
        ['package.xml']
    ),
    (
        os.path.join('share', package_name, 'launch'),
        glob('launch/*.launch.py')
    ),
],

    install_requires=['setuptools'],

    zip_safe=True,

    maintainer='rokey',
    maintainer_email='rokey@example.com',

    description='Lynx robot ROS2 control package',

    license='Apache-2.0',

    entry_points={
        'console_scripts': [
            'lidar_self_filter = lynx_control.lidar_self_filter:main',
            'static_tf_publisher = lynx_control.static_tf_publisher:main',
            'lynx_drive_controller = lynx_control.lynx_drive_controller:main',
        ],
    },
)

