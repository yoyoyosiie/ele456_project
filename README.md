# ELE456 Final Project

Three nodes, connected by topics:

- `my_mapper.py`: builds the occupancy grid from `/scan` + `/odom`, publishes it on `map`, saves `occupancy_map.png`
- `my_planner.py`: reads `map`, picks the closest obstacle not visited yet, publishes it on `goal`
- `my_controller_node.py`: reads `goal`, drives the robot there on `/cmd_vel` (feedback linearization + obstacle avoidance)

## Install (inside the container)

```bash
cd ~
git clone https://github.com/yoyoyosiie/ele456_project.git
cp ~/ele456_project/my_package/my_package/*.py ~/ros2_ws/src/my_package/my_package/
```

Add these three lines to `console_scripts` in `~/ros2_ws/src/my_package/setup.py`:

```python
'my_controller_node = my_package.my_controller_node:main',
'my_mapper = my_package.my_mapper:main',
'my_planner = my_package.my_planner:main',
```

Then build:

```bash
cd ~/ros2_ws && colcon build && source install/setup.bash
```

## Run (one terminal each)

```bash
ros2 launch course_project sim_gui.launch.py world:=world_1
ros2 run my_package grader_w1
ros2 run my_package my_mapper
ros2 run my_package my_planner
ros2 run my_package my_controller_node
```
