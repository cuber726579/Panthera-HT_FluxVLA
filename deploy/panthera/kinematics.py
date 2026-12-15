# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Forward and inverse kinematics for the Panthera 6-DoF arm."""

import hashlib
from pathlib import Path

import numpy as np

TRAINING_URDF_SHA256 = '1a3ca789a350aa5084c58f1c7ff985bb46a08064656178dab29c05b0288fd4f9'


def validate_state_vector(value, width):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (width,) or not np.isfinite(value).all():
        raise ValueError(f'Expected a finite {width}-dimensional state')
    return value


class PantheraKinematics:
    """FK and bounded LOCAL-frame IK for the training base_link -> tool_link chain."""

    def __init__(self, urdf_path, *, expected_sha256=TRAINING_URDF_SHA256):
        if urdf_path is None or not str(urdf_path).strip():
            raise ValueError('Panthera OpenWAM kinematics requires an explicit urdf_path')
        xml = Path(urdf_path).expanduser().read_bytes()
        if expected_sha256 is not None and hashlib.sha256(xml).hexdigest() != expected_sha256:
            raise ValueError(f'Panthera training URDF SHA-256 mismatch for {urdf_path}')

        import pinocchio as pin

        full = pin.buildModelFromXML(xml.decode())
        fingers = [full.getJointId(name) for name in ('gripper_L_joint', 'gripper_R_joint')]
        self.model = pin.buildReducedModel(full, fingers, pin.neutral(full))
        if list(self.model.names)[1:] != [f'joint{i}' for i in range(1, 7)]:
            raise ValueError('Expected Panthera joint1..joint6 in policy order')
        if not self.model.existFrame('tool_link'):
            raise ValueError('Missing tool_link frame')
        self.tool = self.model.getFrameId('tool_link')
        self.lower = np.maximum(self.model.lowerPositionLimit, [-2.7, -.1, -.1, -2.1, -1.7, -2.7])
        self.upper = np.minimum(self.model.upperPositionLimit, [2.7, 3.14, 4.2, 1.6, 1.7, 2.7])
        self.pin = pin

    def fk(self, qpos):
        q = validate_state_vector(qpos, 7)
        if not 0 <= q[6] <= 1:
            raise ValueError('Gripper openness must be in [0, 1]')
        data = self.model.createData()
        self.pin.framesForwardKinematics(self.model, data, q[:6])
        pose = data.oMf[self.tool]
        return np.r_[pose.translation, pose.rotation[:, 0], pose.rotation[:, 1], q[6]].astype(np.float32)

    def ik(self, eef, seed):
        """Return the bounded solution, or the entire previous pose on failure."""
        pin = self.pin
        previous = validate_state_vector(seed, 7)
        eef = np.asarray(eef, dtype=np.float64)
        if eef.shape != (10,):
            raise ValueError('Expected a 10-dimensional tool target')
        if not np.isfinite(eef).all():
            return previous.copy()
        x, y = eef[3:6], eef[6:9]
        if np.linalg.norm(x) < 1e-8:
            return previous.copy()
        x = x / np.linalg.norm(x)
        y = y - (x @ y) * x
        if np.linalg.norm(y) < 1e-8:
            return previous.copy()
        y /= np.linalg.norm(y)
        desired = pin.SE3(np.column_stack((x, y, np.cross(x, y))), eef[:3])
        data = self.model.createData()

        def placement(q):
            pin.forwardKinematics(self.model, data, q)
            pin.updateFramePlacement(self.model, data, self.tool)
            return data.oMf[self.tool]

        q = np.clip(previous[:6], self.lower, self.upper)
        for _ in range(80):
            pose = placement(q)
            error_transform = pose.actInv(desired)
            pos_err = float(np.linalg.norm(error_transform.translation))
            rot_err = float(np.linalg.norm(pin.log3(error_transform.rotation)))
            if pos_err <= 1e-7 and rot_err <= 1e-6:
                return np.r_[q, np.clip(eef[9], 0., 1.)]
            error = pin.log6(error_transform).vector
            jacobian = -pin.Jlog6(error_transform.inverse()) @ pin.computeFrameJacobian(
                self.model, data, q, self.tool, pin.ReferenceFrame.LOCAL)
            step = -jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-5 * np.eye(6), error)
            step *= min(1., .2 / max(float(np.linalg.norm(step, ord=np.inf)), 1e-12))
            score = error @ error
            for fraction in (1., .5, .25, .125):
                candidate = np.clip(pin.integrate(self.model, q, fraction * step), self.lower, self.upper)
                residual = pin.log6(placement(candidate).actInv(desired)).vector
                if residual @ residual < score:
                    q = candidate
                    break
            else:
                break
        pose = placement(q)
        pos_err = float(np.linalg.norm(desired.translation - pose.translation))
        rot_err = float(np.linalg.norm(pin.log3(pose.rotation.T @ desired.rotation)))
        if pos_err <= 5e-4 and rot_err <= 3e-3:
            return np.r_[q, np.clip(eef[9], 0., 1.)]
        return previous.copy()
