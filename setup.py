import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'icarus'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        # rl_nav_node runs the skill pack's policy runner and policy files, and serves web/rl_nav.
        (os.path.join('share', package_name, 'rl_nav'), ['skills/rl_nav_utils.py']),
        (os.path.join('share', package_name, 'rl_nav', 'rl_nav_policy'), glob('skills/rl_nav_policy/*')),
        (os.path.join('share', package_name, 'rl_nav', 'web'), glob('web/rl_nav/*')),
        (os.path.join('share', package_name, 'vision_rl', 'web'), glob('web/vision_rl/*')),
        (os.path.join('share', package_name, 'web'), ['web/index.html']),
        (os.path.join('share', package_name, 'web', 'slam'), glob('web/slam/*')),
        (os.path.join('share', package_name, 'web', 'vlm_static'), glob('web/vlm_static/*')),
        (os.path.join('share', package_name, 'web', 'rl_nav'), glob('web/rl_nav/*')),
        (os.path.join('share', package_name, 'web', 'vision_rl'), glob('web/vision_rl/*')),
        (os.path.join('share', package_name, 'web', 'mvp'), glob('web/mvp/*')),
        (os.path.join('share', package_name, 'vlm_planner'), ['vlm_planner/slam_map.png', 'vlm_planner/people_memory.json']),
        (os.path.join('share', package_name, 'cartpole'), ['mjwarp/Checkpoint_Saves/cartpole_ppo.npz']),
        # rl_nav_unsafe_node's legacy export (untracked; nothing is installed when it's absent).
        (os.path.join('share', package_name, 'rl_nav', 'legacy_policy'),
            glob('mjwarp/nav/exported/policy.onnx*') + glob('mjwarp/nav/exported/policy_io.json')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Manas',
    maintainer_email='manas.agrawal2@gmail.com',
    description='Icarus ROS 2 package',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'icarus_node = icarus.icarus_node:main',
            'rl_nav_node = icarus.rl_nav_node:main',
            'rl_nav_unsafe_node = icarus.rl_nav_unsafe_node:main',
            'distress_node = icarus.distress_node:main',
            'vision_rl_node = icarus.vision_rl_node:main',
            'mapping_adapter = icarus.mapping_adapter:main',
            'slam_navigation = icarus.slam_navigation:main',
            'slam_demo = icarus.slam_demo:main',
            'slam_contrast = icarus.slam_contrast:main',
            'vlm_slam_planner = icarus.vlm_slam_planner:main',
            'demo_orchestrator = icarus.demo_orchestrator:main',
        ],
    },
)
