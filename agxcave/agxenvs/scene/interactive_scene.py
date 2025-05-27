import agxRender
from agxcave.agxenvs.sim.tools import sim as default_sim
from dataclasses import fields   # ← add this import at the top


class InteractiveScene:
    def __init__(self, cfg, sim=None):
        """Initializes the scene with the provided configuration."""
        
        print("[DEBUG] Initializing Push scene...")

        self.sim =  sim or default_sim()  # Global AGX simulation
        self.cfg = cfg
        self.assets = {}

    def _build_scene(self):
        # Process the cfg fields to add assets to the simulation
        print("the robot")
        self.assets['robot'] = Robot(self.sim, cfg.robot)  # Add robot asset
        print("the cart")
        self.assets['cart'] = Cart(self.sim, cfg.cart) 

        print("[DEBUG] Push scene initialization complete.")

    def reset(self):
        """Reset the scene to its initial state."""
        print("[DEBUG] Resetting Push scene...")
        for asset in self.assets.values():
            if hasattr(asset, 'reset'):
                asset.reset()

    def update(self, dt: float):
        """Update all assets in the scene."""
        print(f"[DEBUG] Updating Push scene with dt={dt}...")
        for asset in self.assets.values():
            if hasattr(asset, 'update'):
                asset.update(dt)

    def get_robot(self):
        """Return the robot asset."""
        return self.assets.get('robot', None)

    def get_cart(self):
        """Return the cart asset."""
        return self.assets.get('cart', None)

    def get_asset(self, name: str):
        """Return any asset by name."""
        return self.assets.get(name, None)

    def update(self, dt: float):
        """Update the scene."""
        print(f"[DEBUG] Updating scene with dt={dt}")
        # Update simulation (step simulation forward, etc.)
        pass

    def getObject(self, name):
        try:
            return self.assets[name]
        except KeyError:
            raise KeyError(f"No asset with name '{name}' in this scene. Available: {list(self.assets.keys())}")
    
