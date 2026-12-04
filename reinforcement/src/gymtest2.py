# Load standard modules
from typing import cast

# Load the gymnasium framework and this environemnt
from shooter_env import ShooterEnv
import gymnasium as gym
import pygame
from settings import FPS

def main():
    # Create and initialize gym environment with rendering
    env = gym.make(ShooterEnv.ENV_NAME, render_mode='human')
    env = cast(ShooterEnv, env.unwrapped)
    obs, info = env.reset()
    clock = pygame.time.Clock()

    # Initialize training variables
    finished = False
    total_reward = 0
    step_count = 0

    # Verify 1 episode with 500 training steps without crashing
    while not finished and step_count < 500:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        step_count += 1
        action_name = env.ACTION_LIST[action]
        finished = terminated or truncated

        env.render()
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                finished = True
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                finished = True

        if finished:
            break
    """
        print(f"Step {step_count:5}: "
            f"action={action_name:<10} "
            f"reward={reward:>7.2f} "
            f"life={info['player_health']:3} "
            f"Δx={info['player_movement']:2} "
            f"dmg={info['enemy_damage']:3}, "
            f"ammo={info['ammo']:>3} ({"Ready" if info['ammo_ready'] else " Wait"}) "
            f"grenade={info['grenade']:>3} ({"Ready" if info['grenade_ready'] else " Wait"}) "
            f"{info['items_collected']} ")
    """

    print(f"Total reward after {step_count} steps: {total_reward:.2f}")
    env.close()


if __name__ == '__main__':
    main()
