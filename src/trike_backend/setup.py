from setuptools import find_packages, setup

package_name = 'trike_backend'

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
    description='GTSAM iSAM2 backend for trike multimodal SLAM',
    license='MIT',
    entry_points={
        'console_scripts': [
            'backend_node = trike_backend.backend_node:main',
            'viz_node = trike_backend.viz_node:main',
            'occupancy_node = trike_backend.occupancy_node:main',
            'drift_eval_node = trike_backend.drift_eval_node:main',
            'drift_plot = trike_backend.drift_plot:main',
        ],
    },
)
