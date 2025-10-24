# Karam Daaboul | daaboul@fzi.de

"""Data collectors for different types of demonstration collection."""

import logging
from typing import Any, Dict, Optional
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .dataset_utils import get_features_from_env, build_frame_from_features

logger = logging.getLogger(__name__)


class BaseDataCollector:
    """Base class for data collectors."""
    
    def __init__(self, env):
        self.env = env
        self._features = None

    @property
    def features(self):
        if self._features is None:
            self._features = get_features_from_env(self.env)
        return self._features

    def collect_episode(
        self, 
        dataset: LeRobotDataset, 
        task_name: str = "collect_data",
        features: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> bool:
        """Collect a single episode of data.
        
        Args:
            dataset: LeRobot dataset to save data to
            task_name: Name of the task being performed
            features: Feature definitions for the dataset
            
        Returns:
            True if episode was collected successfully, False otherwise
        """
        raise NotImplementedError("Subclasses must implement collect_episode")


class RandomDataCollector(BaseDataCollector):
    """Collector for random action demonstrations."""
    
    def collect_episode(
        self, 
        dataset: LeRobotDataset, 
        task_name: str = "collect_data",
        features: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> bool:
        """Collect a single episode of random action data.
        
        Args:
            dataset: LeRobot dataset to save data to
            task_name: Name of the task being performed
            features: Feature definitions for the dataset
            
        Returns:
            True if episode was collected successfully, False otherwise
        """
        obs, info = self.env.reset()
        done = False
        truncated = False
        step_count = 0
        
        logger.info("Starting random action episode collection...")
        
        # Use provided features or default to instance features
        if features is None:
            features = self.features

        while not (done or truncated):
            # Get random action
            action = self.env.action_space.sample()
            
            # Build frame based on features schema
            frame = build_frame_from_features(features, obs, action)
            
            # Add frame to dataset
            timestamp = step_count / 60.0  # 60 FPS = 1/60 seconds per frame
            dataset.add_frame(frame, task_name, timestamp)
            
            # Take step in environment
            obs, reward, done, truncated, info = self.env.step(action)
            step_count += 1
            
            if step_count % 100 == 0:
                logger.info(f"Collected {step_count} frames...")
        
        logger.info(f"Episode completed with {step_count} frames")
        return True


class HumanDataCollector(BaseDataCollector):
    """Collector for human teleoperation demonstrations."""
    
    def collect_episode(
        self,
        dataset: LeRobotDataset,
        task_name: str = "collect_data",
        features: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> bool:
        """Collect a single episode of human demonstration data.

        Args:
            dataset: LeRobot dataset to save data to
            task_name: Name of the task being performed
            features: Feature definitions for the dataset

        Returns:
            True if episode was collected successfully, False otherwise
        """
        obs, info = self.env.reset()
        done = False
        truncated = False
        step_count = 0

        logger.info("Starting human demonstration episode collection...")
        logger.info(
            "Use teleoperation controls to demonstrate the task. "
            "Press 't' (keyboard) or L2 button (joystick) to end episode early, "
            "or Ctrl+C to interrupt."
        )
        
        # Use provided features or default to instance features
        if features is None:
            features = self.features

        try:
            while not (done or truncated):
                # Get action from human teleoperation (pass None to use teleoperation)
                obs, reward, done, truncated, info = self.env.step(None)
                
                # Get the actual action that was executed from the environment
                action = self._extract_action_from_info(info)
                
                # Build frame based on features schema
                frame = build_frame_from_features(features, obs, action)
                
                # Add frame to dataset
                timestamp = step_count / 60.0  # 60 FPS = 1/60 seconds per frame
                dataset.add_frame(frame, task_name, timestamp)
                
                step_count += 1
                
                # Log teleoperation control info if available
                if info.get("teleop_override", 0):
                    logger.debug(
                        f"Step {step_count}: Teleoperation action executed: {action}"
                    )
                
                if step_count % 100 == 0:
                    logger.info(f"Collected {step_count} frames...")
                
                # Check for episode termination from teleoperation
                if info.get("teleop_terminate_episode", False):
                    logger.info("Episode terminated by teleoperation command")
                    break
            
        except KeyboardInterrupt:
            logger.info("Episode collection interrupted by user")
            return step_count > 0
        
        logger.info(f"Episode completed with {step_count} frames")
        return True

    def _extract_action_from_info(self, info: Dict[str, Any]) -> np.ndarray:
        """Extract the executed action from environment info.
        
        Args:
            info: Information dictionary from environment step
            
        Returns:
            Action array that was executed
        """
        # Try different possible action sources in info
        if 'teleop_action' in info and info['teleop_action'] is not None:
            action = info['teleop_action']
        elif 'keyboard_action' in info and info['keyboard_action'] is not None:
            action = info['keyboard_action']
        else:
            # If no teleoperation action was provided, use zeros
            action = np.zeros(self.env.action_space.shape)
        
        # Ensure proper format
        if not isinstance(action, np.ndarray):
            action = np.array(action, dtype=np.float32)
        
        return action