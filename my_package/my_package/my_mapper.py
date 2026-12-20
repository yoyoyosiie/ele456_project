import rclpy
import math
import cv2
import numpy as np

from rclpy.node import Node

from nav_msgs.msg import Odometry
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist

#############################################
# Occupancy grid mapper for the final project (Task 2)
# - reads /odom and /scan
# - builds a 400x400 occupancy grid (-10..10 m, 5 cm cells)
# - each cell stores a log-odds value: >0 occupied, <0 free, 0 unknown
# - publishes the map on 'map' for the planner (2 times per second)
# - saves the map as a PNG 60 s after the robot starts moving
#   (the 60 s start with the first /cmd_vel message)
#
# run it in its own terminal next to the controller:
#   ros2 run my_package my_mapper
#############################################
class Mapper(Node):

	# robot pose (from odometry)
	x = 0.0
	y = 0.0
	th = 0.0
	w = 0.0

	# map parameters (from the project instructions)
	x_min = -10.0
	x_max = 10.0
	y_min = -10.0
	y_max = 10.0
	res = 0.05

	# log-odds parameters (same values as example_occupancy_grid.py)
	l_occ = 0.85
	l_free = -0.40
	l_min = -5.0
	l_max = 5.0

	# skip scans when the robot turns faster than this (rad/s), they come out blurred
	w_skip = 1.0

	# timing
	time_limit = 60.0
	map_file = 'occupancy_map.png'

	def __init__(self):
		super().__init__('mapper')

		# grid size in cells
		self.W = math.ceil((self.x_max - self.x_min)/self.res)
		self.H = math.ceil((self.y_max - self.y_min)/self.res)
		self.get_logger().info('map size: %d x %d cells' % (self.W, self.H))

		# the map, all cells start unknown
		self.map = np.zeros((self.H, self.W), dtype=np.float64)

		self.have_odom = False
		self.started = False
		self.start_time = 0.0
		self.saved = False
		self.stamp = 0.0

		# subscribers
		self.odom_subscription = self.create_subscription(Odometry, 'odom', self.odom_callback, 10)
		self.scan_subscription = self.create_subscription(LaserScan, 'scan', self.scan_callback, 10)
		self.cmd_subscription = self.create_subscription(Twist, 'cmd_vel', self.cmd_callback, 1)

		# publishers
		self.publisher_ = self.create_publisher(OccupancyGrid, 'map', 1)

		# timers: show the map (5 Hz), publish the map (2 Hz)
		self.timer = self.create_timer(0.2, self.display_callback)
		self.map_timer = self.create_timer(0.5, self.publish_map)

		cv2.namedWindow('Occupancy Grid Map', cv2.WINDOW_NORMAL)
		cv2.resizeWindow('Occupancy Grid Map', 800, 800)

	#############################################
	# odometry: robot position and yaw
	def odom_callback(self, msg):
		self.x = msg.pose.pose.position.x
		self.y = msg.pose.pose.position.y
		qx = msg.pose.pose.orientation.x
		qy = msg.pose.pose.orientation.y
		qz = msg.pose.pose.orientation.z
		qw = msg.pose.pose.orientation.w
		self.th = math.atan2( 2.0*(qw*qz+qx*qy), 1.0-2.0*(qz*qz+qy*qy) )
		self.w = msg.twist.twist.angular.z
		self.stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
		self.have_odom = True

	#############################################
	# cmd_vel: the 60 s start when the first command is sent
	def cmd_callback(self, msg):
		if not self.started and self.have_odom:
			self.started = True
			self.start_time = self.stamp
			self.get_logger().info('robot started, map will be saved in %d s' % self.time_limit)

	#############################################
	# laser scan: update the map
	def scan_callback(self, msg):
		if not self.have_odom:
			return

		# robot turning too fast -> scan is smeared, skip it
		if abs(self.w) > self.w_skip:
			return

		# robot cell (start of every ray)
		u0, v0 = self.world2map(self.x, self.y)

		i = 0
		for r in msg.ranges:
			th_i = msg.angle_min + i*msg.angle_increment
			i = i+1

			# too close or nan -> useless reading
			if math.isnan(r) or r < msg.range_min:
				continue

			# no hit (inf or max range): free up to max range, no obstacle
			hit = True
			if math.isinf(r) or r >= msg.range_max:
				r = msg.range_max
				hit = False

			# end point of the ray in the world frame
			x_i = r*math.cos(th_i)
			y_i = r*math.sin(th_i)
			x_iW = x_i*math.cos(self.th) - y_i*math.sin(self.th) + self.x
			y_iW = x_i*math.sin(self.th) + y_i*math.cos(self.th) + self.y
			u1, v1 = self.world2map(x_iW, y_iW)

			# cells crossed by the ray
			cells = self.bresenham(u0, v0, u1, v1)

			# all cells before the end point are free
			for (u, v) in cells[:-1]:
				if self.in_map(u, v):
					self.map[v, u] = max(self.l_min, self.map[v, u] + self.l_free)

			# end point is occupied (only if the ray really hit something)
			u, v = cells[-1]
			if self.in_map(u, v):
				if hit:
					self.map[v, u] = min(self.l_max, self.map[v, u] + self.l_occ)
				else:
					self.map[v, u] = max(self.l_min, self.map[v, u] + self.l_free)

	#############################################
	# world -> map cell
	def world2map(self, x, y):
		u = math.floor((x - self.x_min)/self.res)
		v = math.floor((y - self.y_min)/self.res)
		return u, v

	# map -> world (center of the cell)
	def map2world(self, u, v):
		x = self.x_min + (u + 0.5)*self.res
		y = self.y_min + (v + 0.5)*self.res
		return x, y

	def in_map(self, u, v):
		return 0 <= u < self.W and 0 <= v < self.H

	#############################################
	# Bresenham: list of cells on the line between two cells
	def bresenham(self, u0, v0, u1, v1):
		cells = []
		du = abs(u1 - u0)
		dv = abs(v1 - v0)
		su = 1 if u0 < u1 else -1
		sv = 1 if v0 < v1 else -1
		err = du - dv
		while True:
			cells.append((u0, v0))
			if u0 == u1 and v0 == v1:
				break
			e2 = 2*err
			if e2 > -dv:
				err = err - dv
				u0 = u0 + su
			if e2 < du:
				err = err + du
				v0 = v0 + sv
		return cells

	#############################################
	# log-odds -> grayscale image
	# occupied = black (0), free = white (255), unknown = gray (~128)
	def map_image(self):
		p = 1.0 - 1.0/(1.0 + np.exp(self.map))
		img = ((1.0 - p)*255).astype(np.uint8)
		# flip so that +y is up in the image
		img = cv2.flip(img, 0)
		return img

	def save_map(self):
		cv2.imwrite(self.map_file, self.map_image())
		self.get_logger().info('map saved to %s' % self.map_file)

	#############################################
	# publish the map: 100 = occupied, 0 = free, -1 = unknown
	def publish_map(self):
		grid = np.full((self.H, self.W), -1, dtype=np.int8)
		grid[self.map > 2.0] = 100
		grid[self.map < -0.5] = 0

		msg = OccupancyGrid()
		msg.header.frame_id = 'odom'
		msg.info.resolution = self.res
		msg.info.width = self.W
		msg.info.height = self.H
		msg.info.origin.position.x = self.x_min
		msg.info.origin.position.y = self.y_min
		msg.data = grid.flatten().tolist()
		self.publisher_.publish(msg)

	#############################################
	# show the map (with the robot as a green dot) and save it at 60 s
	def display_callback(self):
		img = cv2.cvtColor(self.map_image(), cv2.COLOR_GRAY2BGR)
		u, v = self.world2map(self.x, self.y)
		if self.in_map(u, v):
			# image is flipped
			cv2.circle(img, (u, self.H-1-v), 3, (0, 255, 0), -1)
		cv2.imshow('Occupancy Grid Map', img)
		cv2.waitKey(1)

		if self.started and not self.saved:
			if self.stamp - self.start_time >= self.time_limit:
				self.save_map()
				self.saved = True


def main(args=None):
	rclpy.init(args=args)
	mapper = Mapper()

	try:
		rclpy.spin(mapper)
	except KeyboardInterrupt:
		pass

	# save again on Ctrl-C, so we never lose the map
	mapper.save_map()
	cv2.destroyAllWindows()
	mapper.destroy_node()
	if rclpy.ok():
		rclpy.shutdown()

if __name__ == '__main__':
	main()
