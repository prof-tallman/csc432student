# Load standard modules
from typing import cast

# Load the gymnasium framework and this environemnt
from shooter_env import ShooterEnv
import gymnasium as gym
import pygame


# Mapping keys to environment actions
KEY_TO_ACTION = {
    pygame.K_i: 0,         # Idle
    pygame.K_a: 1,         # Move left
    pygame.K_d: 2,         # Move right
    pygame.K_w: 3,         # Jump
    pygame.K_q: 4,         # Jump left
    pygame.K_e: 5,         # Jump right
    pygame.K_SPACE: 6,     # Shoot
    pygame.K_g: 7,         # Throw grenade
}

def print_controls():
    '''
    Displays the keyboard controls for manually stepping through the game.
    '''
    print("""
    SHOOTER: Manual Environment Testing
    ===================================

    +--------+--------+--------+
    |   Q    |   W    |   E    |
    | Jump L |  Jump  | Jump R |
    +--------+--------+--------+
    |   A    |        |   D    |
    | Move L |        | Move R |
    +--------+--------+--------+

    [ I ]     Idle (advance one step)
    [ SPACE ] Shoot
    [ G ]     Throw grenade

    [ O ]     Print observations
    [ P ]     Print debug information
    [ ESC ]   Exit program

    Each action advances the game by one step.
    ===================================
    """)


def main():
    # Tell the user what to do
    print_controls()

    # Create and initialize gym environment WITH RENDERING
    env = gym.make(ShooterEnv.ENV_NAME, render_mode='human')
    env = cast(ShooterEnv, env.unwrapped)
    obs, info = env.reset()
    env.render()

    # Initialize training variables
    finished = False
    total_reward = 0
    step_count = 0

    # Verify the environment using manually selected actions
    while not finished:

        # Wait for the user to select an action
        event = pygame.event.wait()

        # Allow the user to close the window
        if event.type == pygame.QUIT:
            break

        # Ignore events other than keypresses
        if event.type != pygame.KEYDOWN:
            continue

        # Handle special keyboard commands
        if event.key == pygame.K_ESCAPE:
            break

        elif event.key == pygame.K_o:
            print(f"Observations: {obs}")
            continue

        elif event.key == pygame.K_p:
            for k, v in info.items():
                print(f"{k:<15} : {v}")
            continue

        elif event.key not in KEY_TO_ACTION:
            print_controls()
            continue

        # Perform the selected action
        action = KEY_TO_ACTION[event.key]
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        step_count += 1
        action_name = env.ACTION_LIST[action]
        finished = terminated or truncated

        # Show this next frame
        env.render()

        print(f"Step {step_count:5}: "
              f"action={action_name:<10} "
              f"reward={reward:>7.2f} "
              f"life={info['player_health']:3} "
              f"Δx={info['player_movement']:2} "
              f"stall={info['stall_counter']:2} "
              f"dmg={info['enemy_damage']:3}, "
              f"ammo={info['ammo']:>3} ({'Ready' if info['ammo_ready'] else ' Wait'}) "
              f"grenade={info['grenade']:>3} ({'Ready' if info['grenade_ready'] else ' Wait'}) "
              f"{info['items_collected']} ")

    print(f"Total reward after {step_count} steps: {total_reward:.2f}")
    env.close()


if __name__ == '__main__':
    main()
