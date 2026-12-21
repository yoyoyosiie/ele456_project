import rclpy
import math

from rclpy.node import Node

from geometry_msgs.msg import Twist
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

#############################################
# Controller
# - gets the goal from the planner (my_planner) on 'goal'
# - feedback linearization with lidar obstacle avoidance
#
#   ros2 run my_package my_controller_node
#############################################
class RobotController(Node):

	# control parameters
	v_max = 0.6          # max linear speed (m/s)
	w_max = 1.3          # max angular speed (rad/s)
	k = 2.0              # gain
	b = 0.15             # distance of the controlled point in front of the robot (m)
	#reach_tol = 0.05     # goal reached when closer than this (m), lowered when planner switched to drive-by

	# obstacle avoidance parameters
	r_clear = 0.22       # clearance kept from obstacles (m)
	d_look = 0.9        # only look at obstacles closer than this (m)
	goal_clear = 0.05    # ignore lidar points this close to the goal (m), lowered when planner switched to drive-by
	hysteresis = 0.8    # weight for keeping the previous heading
	d_stop = 0.26        # stop if something in front is closer than this (m)
	d_slow = 0.6        # start slowing down below this (m)
	front_angle = math.radians(20)   # half width of the "front" cone
	step = math.radians(5)           # spacing of the candidate headings

	def __init__(self):
		super().__init__('my_controller_node')

		# robot state
		self.x = 0.0
		self.y = 0.0
		self.theta = 0.0
		self.have_odom = False
		self.scan = None

		# controller state
		self.prev_heading = None

		# goal from the planner
		self.goal = None

		# publishers
		self.publisher_ = self.create_publisher(Twist, 'cmd_vel', 1)

		# subscribers
		self.odom_subscriber = self.create_subscription(Odometry, 'odom', self.odom_callback, 10)
		self.scan_subscriber = self.create_subscription(LaserScan, 'scan', self.scan_callback, 1)
		self.goal_subscriber = self.create_subscription(Point, 'goal', self.goal_callback, 1)

		# timers
		timer_period = 0.1
		self.timer = self.create_timer(timer_period, self.control_callback)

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
	# laser scan: just keep the last one
	def scan_callback(self, msg):
		self.scan = msg

	#############################################
	# goal from the planner
	def goal_callback(self, msg):
		self.goal = (msg.x, msg.y)

	#############################################
	# keep an angle between -pi and pi
	def wrap_angle(self, a):
		return math.atan2(math.sin(a), math.cos(a))

	def distance(self, x1, y1, x2, y2):
		return math.sqrt((x1-x2)**2 + (y1-y2)**2)

	#############################################
	# main loop, runs every 0.1 s
	def control_callback(self):
		if not self.have_odom or self.scan is None or self.goal is None:
			return

		v, w, reached = self.compute_command(self.goal)

		msg = Twist()
		msg.linear.x = float(v)
		msg.angular.z = float(w)
		self.publisher_.publish(msg)

	#############################################
	# compute v and w to go to the goal
	def compute_command(self, goal):

		# goal reached
		#if self.distance(goal[0], goal[1], self.x, self.y) < self.reach_tol:
		#	self.prev_heading = None
		#	return 0.0, 0.0, True

		# point in front of the robot
		c = math.cos(self.theta)
		s = math.sin(self.theta)
		px = self.x + self.b*c
		py = self.y + self.b*s

		# direction and distance to the goal
		goal_h = math.atan2(goal[1]-py, goal[0]-px)
		dist = self.distance(goal[0], goal[1], px, py)

		# obstacles around the robot
		obs_a, obs_r, front_min = self.read_obstacles(goal)

		# pick a heading
		h = self.choose_heading(goal_h, obs_a, obs_r)

		# every direction is blocked: turn in place towards the most open side
		if h is None:
			self.prev_heading = None
			return 0.0, self.turn_to_open_side(), False
		self.prev_heading = h

		# desired velocity of the front point
		speed = min(self.v_max, self.k*dist)
		ux = speed*math.cos(h)
		uy = speed*math.sin(h)

		# feedback linearization
		v = c*ux + s*uy
		w = (-s*ux + c*uy)/self.b

		# no driving backwards: turn in place instead
		if v < 0.0:
			v = 0.0
			if w < 0.0:
				w = -self.w_max
			else:
				w = self.w_max

		# slow down if something is close in front
		if v > 0.0 and front_min < self.d_slow:
			f = (front_min - self.d_stop)/(self.d_slow - self.d_stop)
			if f < 0.0:
				f = 0.0
			if f > 1.0:
				f = 1.0
			v = v*f

		# speed limits (scale v and w together so the path stays the same)
		scale = 1.0
		if abs(v) > self.v_max:
			scale = self.v_max/abs(v)
		if abs(w) > self.w_max:
			if self.w_max/abs(w) < scale:
				scale = self.w_max/abs(w)
		v = v*scale
		w = w*scale

		return v, w, False

	#############################################
	# go through the scan and keep the close obstacles
	# returns their world angles, their distances, and the closest one in front
	def read_obstacles(self, goal):
		obs_a = []
		obs_r = []
		front_min = float('inf')

		d_max = min(self.scan.range_max, self.d_look)

		i = 0
		for r in self.scan.ranges:
			th_i = self.scan.angle_min + i*self.scan.angle_increment
			i = i+1

			# only valid and close readings
			if math.isnan(r) or math.isinf(r):
				continue
			if r < 0.12 or r >= d_max:
				continue

			# closest obstacle in front of the robot (the goal cylinder counts too,
			# so we slow down before reaching it instead of crashing into it)
			if abs(self.wrap_angle(th_i)) < self.front_angle:
				if r < front_min:
					front_min = r

			# direction of the point in the world frame
			a = self.theta + th_i

			# ignore points near the goal when choosing the heading
			x_iW = self.x + r*math.cos(a)
			y_iW = self.y + r*math.sin(a)
			if self.distance(x_iW, y_iW, goal[0], goal[1]) < self.goal_clear:
				continue

			obs_a.append(a)
			obs_r.append(r)

		return obs_a, obs_r, front_min

	#############################################
	# try the goal direction plus one heading every 5 degrees,
	# throw away the ones that hit an obstacle, keep the cheapest one
	def choose_heading(self, goal_h, obs_a, obs_r):

		# candidate headings
		candidates = [goal_h]
		n = int(round(2*math.pi/self.step))
		for j in range(n):
			candidates.append(-math.pi + j*self.step)

		best_h = None
		best_cost = float('inf')

		for h in candidates:

			# is this heading blocked by an obstacle?
			blocked = False
			for j in range(len(obs_r)):
				half = math.asin(min(1.0, self.r_clear/obs_r[j]))
				if abs(self.wrap_angle(obs_a[j] - h)) < half:
					blocked = True
					break
			if blocked:
				continue

			# cost: far from the goal direction is bad, changing heading is bad
			cost = abs(self.wrap_angle(h - goal_h))
			if self.prev_heading is not None:
				cost = cost + self.hysteresis*abs(self.wrap_angle(h - self.prev_heading))

			if cost < best_cost:
				best_cost = cost
				best_h = h

		return best_h

	#############################################
	# find the longest lidar reading and turn towards it
	def turn_to_open_side(self):
		best_i = 0
		best_r = -1.0
		i = 0
		for r in self.scan.ranges:
			if math.isnan(r) or math.isinf(r):
				r = self.scan.range_max
			if r > best_r:
				best_r = r
				best_i = i
			i = i+1

		best = self.wrap_angle(self.scan.angle_min + best_i*self.scan.angle_increment)
		if best < 0.0:
			return -self.w_max
		else:
			return self.w_max

	#############################################
	# stop the robot
	def stop(self):
		self.publisher_.publish(Twist())


def main(args=None):
	rclpy.init(args=args)
	robot_controller = RobotController()

	try:
		rclpy.spin(robot_controller)
	except KeyboardInterrupt:
		pass

	# stop the robot before quitting
	robot_controller.stop()
	robot_controller.destroy_node()
	if rclpy.ok():
		rclpy.shutdown()

if __name__ == '__main__':
	main()
