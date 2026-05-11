from setuptools import find_packages, setup

package_name = 'trike_semantic'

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
    description='YOLO-World live semantic landmark node',
    license='MIT',
    entry_points={
        'console_scripts': [
            'semantic_node = trike_semantic.semantic_node:main',
        ],
    },
)
