from typing import Tuple
import agx


class InertialMeasurementUnit:
    """
    An inertial measurement unit (IMU) that measures velocity, pitch, position, acceleration, etc
    """

    def __init__(
        self,
        attachment_frame: agx.ObserverFrame,
        euler_angle_adjustment: agx.EulerAngles = agx.EulerAngles(),
    ):
        """
        input:
            attachment_frame: The observation frame to read inertial measurement units from
            euler_angle_adjustment: optional adjustment of the frame yaw, pitch and roll, e.g. agx.EulerAngles(yaw, pitch, roll, agx.EulerConvention.ZYXr)
                                    these angles are added to the frame euler angles
        """
        self.attachment_frame = attachment_frame
        quat = agx.Quat()
        euler_angle_adjustment.get(quat)
        self.euler_angle_adjustment = agx.EulerAngles(quat, agx.EulerConvention.ZYXr)

    def get_ypr(self) -> Tuple[float, float, float]:
        quaternion = self.attachment_frame.getRotation()
        # adjust the yaw, pitch and roll if necessary
        angle = (
            agx.EulerAngles(quaternion, agx.EulerConvention.ZYXr).asVec3()
            + self.euler_angle_adjustment.asVec3()
        )
        ypr = agx.EulerAngles(angle, agx.EulerConvention.XYZs)
        return ypr.x(), ypr.y(), ypr.z()

    def get_rpy(self) -> Tuple[float, float, float]:
        quaternion = self.attachment_frame.getRotation()
        # adjust the yaw, pitch and roll if necessary
        angle = (
            agx.EulerAngles(quaternion, agx.EulerConvention.XYZs).asVec3()
            + self.euler_angle_adjustment.asVec3()
        )
        rpy = agx.EulerAngles(angle, agx.EulerConvention.XYZs)
        return rpy.x(), rpy.y(), rpy.z()

    def get_yaw_pitch_roll_diff(self, imu) -> agx.EulerAngles:
        quaternion1: agx.Quat = self.attachment_frame.getRotation()
        quaternion2: agx.Quat = imu.attachment_frame.getRotation()
        quaternion_diff: agx.Quat = quaternion2 * quaternion1.inverse()
        # adjust the yaw, pitch and roll if necessary
        angle = (
            agx.EulerAngles(quaternion_diff, agx.EulerConvention.ZYXr).asVec3()
            + self.euler_angle_adjustment.asVec3()
        )
        return agx.EulerAngles(angle, agx.EulerConvention.ZYXr)

    def get_2d_distance_to(self, point: agx.Vec2) -> float:
        p_frame = self.attachment_frame.getPosition()
        p_frame = agx.Vec2(p_frame.x(), p_frame.y())
        return p_frame.distance(point)

    def get_position(self) -> agx.Vec3:
        return self.attachment_frame.getPosition()

    def transform_point_to_local(self, point: agx.Vec3) -> Tuple[float, float, float]:
        pos = self.attachment_frame.transformPointToLocal(point)
        return pos.x(), pos.y(), pos.z()

    def transform_point_to_world(self, point: agx.Vec3) -> agx.Vec3:
        return self.attachment_frame.transformPointToWorld(point)

    def transform_vector_to_world(self, point: agx.Vec3) -> agx.Vec3:
        return self.attachment_frame.transformVectorToWorld(point)

    def transform_vector_to_local(self, vec: agx.Vec3) -> Tuple[float, float, float]:
        vec = self.attachment_frame.transformVectorToLocal(vec)
        return vec.x(), vec.y(), vec.z()

    def get_velocity(self) -> agx.Vec3:
        return self.attachment_frame.getVelocity()

    def get_local_velocity(self) -> agx.Vec3:
        return self.transform_vector_to_local(self.get_velocity())

    def get_roll_velocity(self) -> agx.Vec3:
        return self.attachment_frame.getAngularVelocity()[0]

    def get_pitch_rate(self) -> agx.Vec3:
        return self.attachment_frame.getAngularVelocity().y()

    def get_acceleration(self) -> agx.Vec3:
        return self.attachment_frame.getAcceleration()

    def get_acceleration_magnitude(self) -> float:
        return self.get_acceleration().length()
