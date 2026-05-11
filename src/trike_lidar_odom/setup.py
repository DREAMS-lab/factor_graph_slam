from setuptools import find_packages, setup

package_name = 'trike_lidar_odom'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='blazair',
    maintainer_email='bharathvdesikan@gmail.com',
    description='KISS-ICP LiDAR odometry for the trike',
    license='MIT',
    entry_points={
        'console_scripts': [
            'lidar_odom_node = trike_lidar_odom.lidar_odom_node:main',
        ],
    },
)
