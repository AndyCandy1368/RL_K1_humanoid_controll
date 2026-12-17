"""Example: the smallest possible driver.

  python scripts/run_course.py --driver examples/straight_driver.py:make_driver

A driver gets a ``CourseState`` every control step (robot pose, ball
position, lap status, ...) and returns the velocity command (vx, vy, wz).
This one just walks forward and steers back to y = 0, so it only gets
through the rough section. Replace it with your own logic.
"""

import math

from k1_course import CourseState


class StraightDriver:
  def reset(self) -> None:
    pass

  def command(self, s: CourseState) -> tuple[float, float, float]:
    heading_error = math.atan2(-s.y, 1.0) - s.yaw
    return 0.5, 0.0, max(-1.0, min(1.0, 1.5 * heading_error))


def make_driver(course, env_id):
  return StraightDriver()
