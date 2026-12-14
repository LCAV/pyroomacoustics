# Test of Wall class and intersection methods
# Copyright (C) 2019  Robin Scheibler, Cyril Cadoux
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# You should have received a copy of the MIT License along with this program. If
# not, see <https://opensource.org/licenses/MIT>.
from __future__ import division

import unittest

import numpy as np

import pyroomacoustics as pra

c0 = np.array(
    [
        [0, 3, 3, 0],
        [0, 0, 0, 0],
        [0, 0, 2, 2],
    ]
)  # left
c1 = np.array(
    [
        [0, 0, 6, 6],
        [8, 8, 8, 8],
        [0, 4, 4, 0],
    ]
)  # right
c2 = np.array(
    [
        [
            0,
            0,
            6,
            3,
        ],
        [
            0,
            8,
            8,
            0,
        ],
        [
            0,
            0,
            0,
            0,
        ],
    ]
)  # floor
c3 = np.array(
    [
        [
            0,
            3,
            6,
            0,
        ],
        [
            0,
            0,
            8,
            8,
        ],
        [
            2,
            2,
            4,
            4,
        ],
    ]
)  # ceiling
c4 = np.array(
    [
        [
            0,
            0,
            0,
            0,
        ],
        [
            0,
            0,
            8,
            8,
        ],
        [
            0,
            2,
            4,
            0,
        ],
    ]
)  # back
c5 = np.array(
    [
        [
            3,
            6,
            6,
            3,
        ],
        [
            0,
            8,
            8,
            0,
        ],
        [
            0,
            0,
            4,
            2,
        ],
    ]
)  # front

# Strange room (not square and inclined roof)
wall_corners_3D = [c0, c1, c2, c3, c4, c5]

absorptions_3D = [0.1, 0.25, 0.25, 0.25, 0.2, 0.15]
scatterings_3D = [0.5, 0.1, 0.4, 0.2, 0.3, 0.5]


def _make_non_convex_3d_room(mic_pos):
    """Build a 3D extruded notched (M-shaped) non-convex room with a single mic."""
    # Floor polygon (CCW): (0,0) -> (2,0) -> (2,2) -> (1,1) -> (0,2)
    corners = np.array([[0.0, 2.0, 2.0, 1.0, 0.0], [0.0, 0.0, 2.0, 1.0, 2.0]])
    mat = pra.Material(energy_absorption=0.1, scattering=0.2)
    room = pra.Room.from_corners(corners, materials=mat, max_order=2)
    room.extrude(3.0, materials=mat)
    room.add_microphone(mic_pos)
    engine = room.room_engine
    engine.set_params(
        pra.constants.get("c"),
        2,  # order of ISM
        0.001,  # energy threshold for rays
        200.0,  # time threshold for rays
        0.1,  # detector radius
        0.004,  # histogram time resolution
        True,  # hybrid model
    )
    return room, engine


def room_factory(walls, obstructing_walls, microphones):
    args = [
        walls,
        obstructing_walls,
        [],
        pra.constants.get("c"),  # speed of sound
        3,
        1e-7,  # energy_thres
        1.0,  # time_thres
        0.5,  # receiver_radius
        0.004,  # hist_bin_size
        True,  # a priori we will always use a hybrid model
    ]

    room = pra.libroom.Room(*args)

    for m in range(microphones.shape[1]):
        room.add_mic(microphones[:, None, m])

    return room


class TestRoomWalls(unittest.TestCase):
    def test_max_dist_3D(self):
        walls = [
            pra.wall_factory(c, [a], [s])
            for c, a, s in zip(wall_corners_3D, absorptions_3D, scatterings_3D)
        ]
        obstructing_walls = []
        microphones = np.array(
            [
                [
                    1,
                ],
                [
                    1,
                ],
                [
                    1,
                ],
            ]
        )

        room = room_factory(walls, obstructing_walls, microphones)

        eps = 0.001
        result = room.get_max_distance()
        correct = np.sqrt(116) + 1
        self.assertTrue(abs(result - correct) < eps)

    def test_same_wall_true3D(self):
        w1 = pra.wall_factory(
            wall_corners_3D[0], absorptions_3D[:1], scatterings_3D[:1]
        )
        w2 = pra.wall_factory(
            wall_corners_3D[0], absorptions_3D[:1], scatterings_3D[:1]
        )
        self.assertTrue(w1.same_as(w2))

    def test_same_wall_false3D(self):
        w1 = pra.wall_factory(
            wall_corners_3D[0], absorptions_3D[:1], scatterings_3D[:1]
        )
        w2 = pra.wall_factory(
            wall_corners_3D[1], absorptions_3D[:1], scatterings_3D[:1]
        )
        self.assertTrue(not w1.same_as(w2))

    def test_same_wall_false3D_more_corners(self):
        # Modification of wall_corners_3D[0]: adding a corner => 5 corners wall
        c1 = np.array([[0, 3, 3, 1.5, 0], [0, 0, 0, 0, 0], [0, 0, 2, 1.5, 2]])

        w1 = pra.wall_factory(
            wall_corners_3D[0], absorptions_3D[:1], scatterings_3D[:1]
        )
        w2 = pra.wall_factory(c1, absorptions_3D[:1], scatterings_3D[:1])
        self.assertTrue(not w1.same_as(w2))

    def test_next_wall_hit(self):
        walls = [
            pra.wall_factory(c, [a], [s])
            for c, a, s in zip(wall_corners_3D, absorptions_3D, scatterings_3D)
        ]
        obstructing_walls = []
        microphones = np.array(
            [
                [
                    1.0,
                ],
                [
                    1.0,
                ],
                [
                    1.0,
                ],
            ]
        )

        room = room_factory(walls, obstructing_walls, microphones)

        eps = 0.001

        # start on one empty space
        start = [-2, 4, 1]

        # end at the same (x,y) but very high in the sky
        end = [5, -3, 1]

        # correct intersection
        result = np.array([0, 2, 1])

        ttuple = room.next_wall_hit(start, end, False)

        correct_result = np.allclose(ttuple[0], result, atol=eps)
        correct_next_wall = ttuple[1] == 4
        correct_distance = np.allclose(ttuple[2], np.linalg.norm(result - start))

        self.assertTrue(correct_next_wall and correct_result and correct_distance)

    def test_next_wall_nohit(self):
        walls = [
            pra.wall_factory(c, [a], [s])
            for c, a, s in zip(wall_corners_3D, absorptions_3D, scatterings_3D)
        ]
        obstructing_walls = []
        microphones = np.array(
            [
                [
                    1,
                ],
                [
                    1,
                ],
                [
                    1,
                ],
            ]
        )

        room = room_factory(walls, obstructing_walls, microphones)

        eps = 0.001

        # start outside the room
        start = [-1, -1, -1]

        # end outside the room
        end = [-2, -3, -1]

        ttuple = room.next_wall_hit(start, end, False)

        self.assertTrue(ttuple[1] == -1)

    def test_contains_3D(self):
        walls = [
            pra.wall_factory(c, [a], [s])
            for c, a, s in zip(wall_corners_3D, absorptions_3D, scatterings_3D)
        ]
        obstructing_walls = []
        microphones = np.array([[1.0], [1.0], [1.0]])

        room = room_factory(walls, obstructing_walls, microphones)

        self.assertTrue(room.contains(microphones[:, 0]))

    def test_notcontains_3D(self):
        walls = [
            pra.wall_factory(c, [a], [s])
            for c, a, s in zip(wall_corners_3D, absorptions_3D, scatterings_3D)
        ]
        obstructing_walls = []
        microphones = np.array([[5.0], [7.0], [40]])

        room = room_factory(walls, obstructing_walls, microphones)

        self.assertTrue(not room.contains(microphones[:, 0]))

    def test_scat_ray_blocked_3D(self):
        # Hit on west wall (x=0, y=1.9, z=1.5); mic at (1.5, 1.2, 1.5) is across
        # the central notch, so the scattered shadow ray is obstructed.
        room, engine = _make_non_convex_3d_room([1.5, 1.2, 1.5])
        west_wall = room.get_wall_by_name("4")  # edge (0, 2) -> (0, 0)
        self.assertTrue(np.allclose(west_wall.corners[0, :], 0.0))

        reached = engine.scat_ray(
            [1_000_000.0], west_wall, [0.5, 0.0, 1.5], [0.0, 1.9, 1.5], 0.0
        )
        self.assertFalse(reached)
        hist = engine.microphones[0].histograms[0].get_hist()
        self.assertEqual(float(np.sum(hist)), 0.0)

    def test_scat_ray_ok_3D(self):
        # Hit on west wall (x=0, y=1.9, z=1.5); mic at (0.5, 0.2, 1.5) has clear
        # line of sight inside the lower open section of the room.
        room, engine = _make_non_convex_3d_room([0.5, 0.2, 1.5])
        west_wall = room.get_wall_by_name("4")  # edge (0, 2) -> (0, 0)
        self.assertTrue(np.allclose(west_wall.corners[0, :], 0.0))

        reached = engine.scat_ray(
            [1_000_000.0], west_wall, [1.8, 0.2, 1.5], [0.0, 1.9, 1.5], 0.0
        )
        self.assertTrue(reached)
        hist = engine.microphones[0].histograms[0].get_hist()
        self.assertGreater(float(np.sum(hist)), 0.0)

    def test_scat_ray_wrong_side_3D(self):
        # Previous hit and microphone on opposite sides of the reflecting wall
        # must reject the scattered ray.
        room, engine = _make_non_convex_3d_room([0.5, 0.2, 1.5])
        west_wall = room.get_wall_by_name("4")
        reached = engine.scat_ray(
            [1_000_000.0], west_wall, [-1.0, 0.2, 1.5], [0.0, 1.9, 1.5], 0.0
        )
        self.assertFalse(reached)
        hist = engine.microphones[0].histograms[0].get_hist()
        self.assertEqual(float(np.sum(hist)), 0.0)


if __name__ == "__main__":
    unittest.main()
