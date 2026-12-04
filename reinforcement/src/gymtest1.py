# Load this environemnt directly
# This creates an environment directly by explicitly instantiating the class.
# It is probably more standard to go through gymnasium, but it's helpful to
# see this direct way as one possibility
from shooter_env import ShooterEnv

def main():
    # Manually create and initialize a headless environment
    env = ShooterEnv(render_mode=None)
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Initial Observations: {obs}")
    print(f"Initial Debug Info:")
    for k, v in info.items():
        print(f"{k:<15} : {v}")
    print()

    # Initialize training variables
    finished = False
    total_reward = 0
    step_count = 0

    # Verify 1 episode with 500 training steps without crashing
    while not finished and step_count < 150:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        env.render() # Does nothing since we initialized render_mode=None
        total_reward += reward
        step_count += 1
        action_name = ShooterEnv.ACTION_LIST[action]
        finished = terminated or truncated

        print(f"Step {step_count:5}: "
            f"action={action_name:<10} "
            f"reward={reward:>7.2f} "
            f"life={info['player_health']:3} "
            f"Δx={info['player_movement']:2} "
            f"dmg={info['enemy_damage']:3}, "
            f"ammo={info['ammo']:>3} ({"Ready" if info['ammo_ready'] else " Wait"}) "
            f"grenade={info['grenade']:>3} ({"Ready" if info['grenade_ready'] else " Wait"}) "
            f"{info['items_collected']} ")

    print(f"Total reward after {step_count} steps: {total_reward:.2f}")
    env.close()


if __name__ == '__main__':
    main()
