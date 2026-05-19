from setuptools import setup
import os
from glob import glob

package_name = 'path_plan_pkg'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='A.K',
    maintainer_email='a.k@mail.com',
    description='Path planning package',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'path_follower = path_plan_pkg.path_follower:main',
            'path_publisher = path_plan_pkg.path_publisher:main',
            'odom_transformer = path_plan_pkg.odom_transformer:main',
        ],
    },
)