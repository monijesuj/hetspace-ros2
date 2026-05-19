from setuptools import setup
from glob import glob
import os

package_name = 'hetspace_mapping'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='James',
    maintainer_email='jamesisegunoluwa@gmail.com',
    description='Single-agent occupancy + semantic mapping for HetSpace.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'semantic_mapper_node = hetspace_mapping.semantic_mapper_node:main',
            'imu_corrector_node = hetspace_mapping.imu_corrector_node:main',
        ],
    },
)
