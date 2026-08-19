from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from tqdm import tqdm
import numpy as np
import torch
import collections
import random

# added
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1].absolute()))
from smarts.core.observations import Observation
from smarts.core.utils.episodes import episodes
from smarts.env.utils.observation_conversion import ObservationOptions
from smarts.sstudio.scenario_construction import build_scenarios

import numpy as np
import math
from typing import Dict, List, NamedTuple, Optional, Tuple


class TrainState(NamedTuple): #added
    ego_speed: float
    # ego_position: np.ndarray # 暂时不考虑position属性
    ego_x: float
    ego_y: float
    ego_travelled: float
    """Center coordinate of the vehicle bounding box's bottom plane. `shape=(3,)`. `dtype=np.float64`."""
    social_speed_former: float
    social_speed_behind: float
    social_dist_former: float
    """Calculated with"""
    social_dist_behind: float
    """To Judge whether ego is going to dead"""
    ego_dead: int

def distance(a, b): # 三维坐标系直线距离计算
    sum = 0
    for i in range(2):
        sum += pow((a[i] - b[i]), 2)
    return math.sqrt(sum)

def Assignment(obs: Observation): #调用obs状态，输出实际用到的六维数据，包含ego速度、ego位置、前后车行驶速度与相对距离
    state = TrainState
    state.ego_speed = obs.ego_vehicle_state.speed
    state.ego_x = obs.ego_vehicle_state.position[0]
    state.ego_y = obs.ego_vehicle_state.position[1]
    state.ego_travelled = obs.distance_travelled
    #state.ego_position = obs.ego_vehicle_state.position[0]

    # 调用neighborhood状态获取相邻车辆速度与位置信息
    if "neighborhood_vehicle_states" not in obs:
        state.social_speed_behind = 0
        state.social_dist_behind = 75
        state.social_speed_former = 15
        state.social_dist_former = 75
    else:
        state.social_speed_former = obs.neighborhood_vehicle_states[0].speed
        state.social_dist_former = distance(obs.neighborhood_vehicle_states[0].position, obs.ego_vehicle_state.position)
        if len(obs.neighborhood_vehicle_states) > 1: 
            state.social_speed_behind = obs.neighborhood_vehicle_states[1].speed
            state.social_dist_behind = distance(obs.neighborhood_vehicle_states[1].position, obs.ego_vehicle_state.position)
        else:
            state.social_speed_behind = 0
            state.social_dist_behind = 75    
    
    state.ego_dead = 0
   
    output = np.array([state.ego_speed, state.ego_x, state.ego_y, state.ego_dead, state.social_speed_former, state.social_speed_behind, state.social_dist_former, state.social_dist_behind], dtype=float)
    return output
    # return state