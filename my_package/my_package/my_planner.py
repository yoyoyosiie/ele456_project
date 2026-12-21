import rclpy
import math
import numpy as np

from rclpy.node import Node

from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from nav_msgs.msg import OccupancyGrid

#############################################
# - reads the map from the mapper ('map')
# - picks the closest obstacle that was not visited yet
# - publishes it on 'goal' for the controller

#   ros2 run my_package my_planner
#############################################
class Planner(Node):

	# robot pose (from odometry)
	x = 0.0
	y = 0.0
	theta = 0.0

	# a cylinder closer than this to a visited spot is already visited (m)
	# (bigger than the cylinder, because cylinders look a bit smeared on the map)
	visit_radius = 0.9
	# goal reached when the robot is closer than this (m)
	reach_tol = 0.38
	# cylinder radius (m)
	cyl_radius = 0.1
	# drive by: pass this far to the side of the cylinder center (m)
	side = 0.365
	# stay inside the arena (-10..10 m), with some margin
	edge = 9.0

	def __init__(self):
		super().__init__('planner')

		self.have_odom = False
		self.grid = None

		# list of visited cylinders (x, y)
		self.visited = []
		self.goal = None

		# publishers
		self.publisher_ = self.create_publisher(Point, 'goal', 1)

		# subscribers
		self.odom_subscriber = self.create_subscription(Odometry, 'odom', self.odom_callback, 10)
		self.map_subscriber = self.create_subscription(OccupancyGrid, 'map', self.map_callback, 1)

		# timers
		timer_period = 0.2
		self.timer = self.create_timer(timer_period, self.plan_callback)
		

	#############################################
	# odometry: robot position and orientation
	def odom_callback(self, msg):
		self.x = msg.pose.pose.position.x
		self.y = msg.pose.pose.position.y
		qx = msg.pose.pose.orientation.x
		qy = msg.pose.pose.orientation.y
		qz = msg.pose.pose.orientation.z
		qw = msg.pose.pose.orientation.w
		self.theta = math.atan2( 2.0*(qw*qz+qx*qy), 1.0-2.0*(qz*qz+qy*qy) )
		self.have_odom = True

	#############################################
	# map from the mapper: keep it as a 2D array
	def map_callback(self, msg):
		self.res = msg.info.resolution
		self.x_min = msg.info.origin.position.x
		self.y_min = msg.info.origin.position.y
		self.grid = np.array(msg.data).reshape(msg.info.height, msg.info.width)
		

	def distance(self, x1, y1, x2, y2):
		return math.sqrt((x1-x2)**2 + (y1-y2)**2)
	

	#############################################
	# pick a goal and publish it, every 0.2 s
	def plan_callback(self):
	
		if not self.have_odom or self.grid is None:
			return

		# mark any cylinder we came close to as visited
		self.mark_visited()

		self.goal = self.choose_goal()

		# drive by: aim at a point next to the cylinder, not at the cylinder
		gx = self.goal[0]
		gy = self.goal[1]
		a = math.atan2(gy - self.y, gx - self.x)
		px = gx - self.side*math.sin(a)
		py = gy + self.side*math.cos(a)

		msg = Point()
		msg.x = float(px)
		msg.y = float(py)
		self.publisher_.publish(msg)
		
	#############################################
	# mark every obstacle close to the robot as visited
	def mark_visited(self):
		rows, cols = np.nonzero(self.grid == 100)

		for k in range(len(rows)):
			cx = self.x_min + (cols[k] + 0.5)*self.res
			cy = self.y_min + (rows[k] + 0.5)*self.res

			# close enough? (the cell is on the surface, the center is a bit further)
			if self.distance(cx, cy, self.x, self.y) > self.reach_tol - self.cyl_radius:
				continue

			# already in the list?
			old = False
			for (vx, vy) in self.visited:
				if self.distance(cx, cy, vx, vy) < self.visit_radius:
					old = True
			if old:
				continue

			# save the center of the cylinder
			a = math.atan2(cy - self.y, cx - self.x)
			self.visited.append((cx + self.cyl_radius*math.cos(a), cy + self.cyl_radius*math.sin(a)))
			self.get_logger().info('visited %d cylinders' % len(self.visited))

	#############################################
	# goal = closest occupied cell that is not on a visited cylinder
	def choose_goal(self):
		best_d = float('inf')
		goal = None

		# all occupied cells (row v, column u)
		rows, cols = np.nonzero(self.grid == 100)

		for k in range(len(rows)):
			# cell center in the world frame
			cx = self.x_min + (cols[k] + 0.5)*self.res
			cy = self.y_min + (rows[k] + 0.5)*self.res

			# skip cylinders we already visited
			old = False
			for (vx, vy) in self.visited:
				if self.distance(cx, cy, vx, vy) < self.visit_radius:
					old = True
			if old:
				continue

			d = self.distance(cx, cy, self.x, self.y)
			if d < best_d:
				best_d = d
				goal = (cx, cy)

		# nothing new on the map: go straight ahead,
		# but if that is outside the arena go back to the middle
		if goal is None:
			gx = self.x + 2.0*math.cos(self.theta)
			gy = self.y + 2.0*math.sin(self.theta)
			if abs(gx) > self.edge or abs(gy) > self.edge:
				gx = 0.0
				gy = 0.0
			return (gx, gy)

		# the cell is on the side of the cylinder facing us,
		# so the center is a bit further away
		a = math.atan2(goal[1] - self.y, goal[0] - self.x)
		return (goal[0] + self.cyl_radius*math.cos(a), goal[1] + self.cyl_radius*math.sin(a))


def main(args=None):
	rclpy.init(args=args)
	planner = Planner()

	rclpy.spin(planner)

	planner.destroy_node()
	rclpy.shutdown()

if __name__ == '__main__':
	main()
