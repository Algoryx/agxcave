import os

import agx
import agxOSG
import agxVehicle

from agxPythonModules.utils.environment import simulation, application, root
from agxPythonModules.agxGym.envs.models.model_utils import reset_bodies, reset_constraints

from openplx.Physics import Physics_Signals_RealInputSignal as RealInputSignal

import openplx


class KomatsuExcavator:
    """
    Base class for Komatsu excavator
    """

    def __init__(self):
        self.plx_model_path = "KomatsuExcavator"
        self.target_speed = 0

        self.cyl_names = [
            "bucket_cyl",
            "arm_cyl",
            "right_boom_cyl",
            "left_boom_cyl",
            "right_tilt_cyl",
            "left_tilt_cyl",
        ]
        self.frame_names = ["base", "boom", "arm", "bucket", "tilt", "roto"]

        dir_path = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(dir_path, "komatus/excavator.openplx")
        self.result = application().loadOpenPlxFile(file_path, root())
        self.openplx_scene = self.result.scene()

        self.input_queue = self.result.getInputSignalQueue()
        self.output_queue = self.result.getOutputSignalQueue()
        self.assembly = self.result.assembly()

        self._setup_inputs_outputs()

        self.main_body = simulation().getRigidBody("KomatsuExcavator.Body")

        self.tracks = [
            agxVehicle.Track.find(simulation(), "KomatsuExcavator.right_track"),
            agxVehicle.Track.find(simulation(), "KomatsuExcavator.left_track"),
        ]
        self._setup_track_visual(root())

        # Needed for reset of excavator
        self._bodies = list(self.assembly.getRigidBodies())
        self._bodies += [rb for track in self.tracks for rb in track.getRigidBodies()]
        self._constraints = list(self.assembly.getConstraints())
        self._init_transforms = [rb.getLocalTransform() for rb in self._bodies]

    def reset(self):
        reset_bodies(self._bodies, self._init_transforms)
        reset_constraints(self._constraints)

    def _setup_cylinders(self):
        self.velocity_inputs = dict()
        self.velocity_outputs = dict()
        self.position_outputs = dict()
        self.force_outputs = dict()
        self.force_range_inputs = dict()
        self.force_range_outputs = dict()
        for name in self.cyl_names:
            self.velocity_inputs[name] = self.openplx_scene.getObject(
                name + ".cyl_motor.target_linear_velocity_input"
            )
            assert self.velocity_inputs[name], name + " velocity input not found"

            self.force_range_inputs[name] = self.openplx_scene.getObject(
                name + ".cyl_motor.force_range_input"
            )
            assert self.force_range_inputs[name], name + " force range input not found"

            self.velocity_outputs[name] = self.openplx_scene.getObject(
                name + ".main_prismatic.velocity_output"
            )
            assert self.velocity_outputs[name], name + " velocity output not found"

            self.position_outputs[name] = self.openplx_scene.getObject(
                name + ".main_prismatic.position_output"
            )
            assert self.velocity_outputs[name], name + " position output not found"

            self.force_outputs[name] = self.openplx_scene.getObject(
                name + ".cyl_motor.force_output"
            )
            assert self.force_outputs[name], name + " force output not found"

            self.force_range_outputs[name] = self.openplx_scene.getObject(
                name + ".cyl_motor.force_range_output"
            )
            assert self.force_range_outputs[name], (
                name + " force range output not found"
            )

    def _setup_observer_frame_outputs(self):
        self.frame_pos_outputs = dict()
        self.frame_rpy_outputs = dict()

        for name in self.frame_names:
            self.frame_pos_outputs[name] = self.openplx_scene.getObject(
                name + "_pos_output"
            )
            assert self.frame_pos_outputs[name], (
                name + " frame position output not found"
            )
            self.frame_rpy_outputs[name] = self.openplx_scene.getObject(
                name + "_rpy_output"
            )
            assert self.frame_rpy_outputs[name], (
                name + " frame roll, pitch, yaw output not found"
            )

    def _setup_inputs_outputs(self):
        right_input = self.openplx_scene.getObject(
            "right_track_motor.target_angular_velocity_input"
        )
        assert right_input
        left_input = self.openplx_scene.getObject(
            "left_track_motor.target_angular_velocity_input"
        )
        assert left_input
        self.track_motor_inputs = [right_input, left_input]

        self.body_rot_input = self.openplx_scene.getObject(
            "body_rot_motor.target_angular_velocity_input"
        )
        assert self.body_rot_input
        self.bucket_rot_input = self.openplx_scene.getObject(
            "bucket_rot_motor.target_angular_velocity_input"
        )
        assert self.bucket_rot_input
        self.bucket_rot_output = self.openplx_scene.getObject(
            "TiltRotHinge.angular_velocity_output"
        )
        assert self.bucket_rot_output
        self.body_rot_output = self.openplx_scene.getObject(
            "RotCenterHinge.angular_velocity_output"
        )
        assert self.body_rot_output
        self.bucket_rot_position_output = self.openplx_scene.getObject(
            "TiltRotHinge.angle_output"
        )
        assert self.bucket_rot_position_output
        self.body_rot_position_output = self.openplx_scene.getObject(
            "RotCenterHinge.angle_output"
        )
        assert self.body_rot_position_output
        self.bucket_rot_torque_output = self.openplx_scene.getObject(
            "bucket_rot_motor.torque_output"
        )
        assert self.bucket_rot_torque_output
        self.body_rot_torque_output = self.openplx_scene.getObject(
            "body_rot_motor.torque_output"
        )
        assert self.body_rot_torque_output

        self._setup_cylinders()
        self._setup_observer_frame_outputs()

    def _setup_track_visual(self, root):
        # [0.001].scale in the name scales the obj mesh
        shoe_visual_data = agxOSG.readNodeFile(
            os.path.join(os.path.dirname(__file__), "komatsu/excavator_shoe.obj.[0.001].scale"),
            False
        )
        shoe_visual_transform = agxOSG.Transform()
        shoe_visual_transform.addChild(shoe_visual_data)

        # tracks = agxVehicle.Track.findAll(simulation())
        for track in self.tracks:
            it = track.nodes().begin()
            while it != track.nodes().end():
                node = it.get()
                geom = node.getRigidBody().getGeometries()[0]
                # Remove the box visual create by plx
                old_gn = agxOSG.findGeometryNode(geom, root)
                old_gn.removeFromParents()
                # Add new visual, using obj-file
                gn = agxOSG.GeometryNode(geom)
                gn.addChild(shoe_visual_transform)
                root.addChild(gn)

                it.inc()

    def get_mass(self):
        """
        Get total mass of excavator
        """
        mass = 0
        bodies = simulation().getRigidBodies()
        for body in bodies:
            mass += body.getMassProperties().getMass()

        return mass

    def set_left_track_driving_speed(self, target_speed):
        self.input_queue.send(
            RealInputSignal.create(target_speed, self.track_motor_inputs[1])
        )

    def set_right_track_driving_speed(self, target_speed):
        self.input_queue.send(
            RealInputSignal.create(target_speed, self.track_motor_inputs[0])
        )

    def set_cylinder_speed(self, target_speed, cyl_name):
        # We need to enable this again, since we disable it to reset
        motor_constraint = simulation().getConstraint1DOF(
            self.plx_model_path + "." + cyl_name + ".cyl_motor"
        )
        # motor_constraint.getMotor1D().setLockedAtZeroSpeed(True)

        self.input_queue.send(
            RealInputSignal.create(target_speed, self.velocity_inputs[cyl_name])
        )

    def set_body_rot_speed(self, target_speed):
        self.input_queue.send(RealInputSignal.create(target_speed, self.body_rot_input))

    def set_bucket_rot_speed(self, target_speed):
        self.input_queue.send(
            RealInputSignal.create(target_speed, self.bucket_rot_input)
        )

    def set_cyl_force_range(self, force_range_min, force_range_max, cyl_name):
        force_range = openplx.Math.Vec2.from_xy(force_range_min, force_range_max)
        self.input_queue.send(
            RealInputSignal.create(force_range, self.force_range_inputs[cyl_name])
        )

    def get_cylinder_speed(self, cyl_name):
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.velocity_outputs[cyl_name].getName()]

    def get_cylinder_position(self, cyl_name):
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.position_outputs[cyl_name].getName()]

    def _get_angle(self, output):
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        angle = signal_values[output.getName()]
        return (angle + agx.PI) % (2 * agx.PI) - agx.PI

    def get_body_rot_position(self):
        return self._get_angle(self.body_rot_position_output)

    def get_bucket_rot_position(self):
        return self._get_angle(self.bucket_rot_position_output)

    def get_body_rot_speed(self):
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.body_rot_output.getName()]

    def get_bucket_rot_speed(self):
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.bucket_rot_output.getName()]

    def get_cylinder_force(self, cyl_name):
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.force_outputs[cyl_name].getName()]

    def get_body_rot_torque(self):
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.body_rot_torque_output.getName()]

    def get_bucket_rot_torque(self):
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.bucket_rot_torque_output.getName()]

    def get_cylinder_force_range(self, cyl_name):
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.force_range_outputs[cyl_name].getName()]

    def get_frame_position(self, name):
        """
        Get the position of the named frame
        """
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.frame_pos_outputs[name].getName()]

    def get_frame_rpy(self, name):
        """
        Get the roll, pitch and yaw of the named frame
        """
        signal_values = {
            signal.source().getName(): signal.value().value()
            for signal in self.output_queue.getSignals()
        }
        return signal_values[self.frame_rpy_outputs[name].getName()]
