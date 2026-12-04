# Load Pygame and the other standard modules
import numpy as np
import pygame

# Load the gymnasium framework
import gymnasium as gym
from gymnasium.spaces import Discrete, Box
from gymnasium.envs.registration import register

# Load the game itself
from engine import GameEngine
from controller import GameController
from settings import (SCREEN_WIDTH, SCREEN_HEIGHT, 
                      ENVIRONMENT, Direction)


#------------------------------------------------------------------------------
# Constants for this gym environment

MAX_STALL_STEPS = 100
MAX_EPISODE_STEPS = 5000
MAX_OBSERVATION_DISTANCE = 999


#------------------------------------------------------------------------------
# Debugging info is rendered to the screen

ORANGE = (255, 165, 0)
YELLOW = (255, 255, 0)
WHITE = (255, 255, 255)
BLACK = (64, 64, 64)
TEXT_PADDING = 2
font: pygame.font.Font | None = None

def get_hud_font() -> pygame.font.Font:
    '''
    Lazily initializes the shared font used to render debugging information.
    '''
    global font

    if font is None:
        font = pygame.font.SysFont(None, 24)

    return font

def draw_text_with_bg(screen, text, pos, text_color, bg_color=BLACK):
    '''
    Renders text onto the screen with a padded background rectangle to
    improve readability. The position specifies the top-right corner
    of the text. Returns the text rectangle for positioning subsequent
    elements on the screen.
    '''

    font = get_hud_font()
    rendered_text = font.render(text, True, text_color)
    text_rect = rendered_text.get_rect(topright=pos)
    bg_rect = pygame.Rect(
        text_rect.left - TEXT_PADDING,
        text_rect.top - TEXT_PADDING,
        text_rect.width + 2 * TEXT_PADDING,
        text_rect.height + 2 * TEXT_PADDING
    )
    pygame.draw.rect(screen, bg_color, bg_rect)
    screen.blit(rendered_text, text_rect)
    return text_rect

def draw_huds_info(screen, total, reward, info):
    '''
    Displays reinforcement learning statistics in the upper-right corner
    of the game screen. Includes the cumulative episode reward, the reward
    for the current step, and any additional debugging information.
    Updates the display after all statistics have been drawn.
    '''
        
    width = screen.get_width()
    ttext = f"Total:  {total:.2f}"
    rtext = f"Reward: {reward:.2f}"
    tr = draw_text_with_bg(screen, ttext, (width - 10, 10), ORANGE)
    rr = draw_text_with_bg(screen, rtext, (width - 10, tr.bottom+5), YELLOW)
    if info is not None:
        info_y = rr.bottom + 5
        for key, value in info.items():
            text = f"{key}: {value}"
            text_rect = draw_text_with_bg(screen, text, (width - 10, info_y), WHITE)
            info_y = text_rect.bottom + 2
    pygame.display.update()


#------------------------------------------------------------------------------
# Create and register the gymnasium environment

class ShooterEnv(gym.Env):
    '''
    Wrapper class that creates a gym interface to the original game engine.
    '''

    ENV_NAME = 'Shooter-v0'

    ACTION_LIST = [ 'Idle', 'Run Left', 'Run Right', 'Jump', 
                    'Jump Left', 'Jump Right', 'Shoot', 'Grenade' ]

    # Hints for registered environments; ignored otherwise
    metadata = {
        'render_modes': ['human', 'rgb_array'],
        'render_fps': 60
    }

    def __init__(self, render_mode=None):
        '''
        Initializes a new Gymnasium environment for the Shooter Game. Loads the
        game engine into the background and defines the action space and the
        observation space.

        Action Space:
          0: Idle
          1: Move Left
          2: Move Right
          3: Jump
          4: Jump Left
          5: Jump Right
          6: Shoot Bullet
          7: Throw Grenade

        Starter Observation Space (6 features):
          Health          [0, ENVIRONMENT.MAX_HEALTH]
          Enemy Facing    [0, 1]
          Enemy dx        [-MAX_OBSERVATION_DISTANCE, MAX_OBSERVATION_DISTANCE]
          Enemy dy        [-MAX_OBSERVATION_DISTANCE, MAX_OBSERVATION_DISTANCE]
          Exit dx         [-MAX_OBSERVATION_DISTANCE, MAX_OBSERVATION_DISTANCE]
          Exit dy         [-MAX_OBSERVATION_DISTANCE, MAX_OBSERVATION_DISTANCE]

        Starter Reward System:
          Player Dies:    -1000
          Level Complete: +1000
          Player Health:  -2/HP lost

        Students are expected to design and extend both the observation
        space and the reward system.
        '''

        # Initialize the PyGame environment
        super().__init__()
        pygame.init()
        pygame.mixer.init()

        # The main game environment is contained in a GameEngine object. The
        # second parameter should be time_based=False, to indicate the game is
        # being played by a computer agent who runs faster than 60 fps. While
        # human players prefer 60 fps and time-based animation counters, bots
        # often run at much faster rates. The time-based counters would seem
        # excessively long (e.g., 60 frames in a human-based game should take
        # 1s, but 60 frames in a bot-based game might only be 10us. Therefore,
        # all bot environments use frame-based counters, so time_based=False.
        #
        # Rendering Modes
        #  => 'human':     Display the episode to a human viewer
        #  => 'rgb_array': Calculate the full video frames without display them
        #  => None:        No video rending; background processing only

        self.render_mode = render_mode

        if self.render_mode == 'human':
            pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption('Shooter')
            self.screen = pygame.display.get_surface()
            self.game = GameEngine(self.screen, False)
        
        elif self.render_mode == 'rgb_array':
            pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.HIDDEN)
            self.screen = pygame.display.get_surface()
            self.game = GameEngine(self.screen, False)
        
        else:
            pygame.display.set_mode((1, 1), pygame.HIDDEN)
            self.game = GameEngine(None, False)

        # Define the action space (e.g., left, right, jump, shoot, throw).
        self.action_space = Discrete(len(self.ACTION_LIST))

        # Define the range of values in the observation space.
        # Note that 'lows' and 'highs' are parallel arrays and also match the
        # order of elements in the '_get_observation()' function
        # TODO: Extend these bounds when adding observation features.
        obs_lows = (
            [0]                                # Player health
            + [0]                              # Enemy facing player
            + [-MAX_OBSERVATION_DISTANCE] * 4  # Enemy and exit positions
        )

        obs_highs = (
            [ENVIRONMENT.MAX_HEALTH]            # Player health
            + [1]                              # Enemy facing player
            + [MAX_OBSERVATION_DISTANCE] * 4   # Enemy and exit positions
        )

        self.observation_space = Box(
            low=np.array(obs_lows, dtype=np.float32),
            high=np.array(obs_highs, dtype=np.float32),
            dtype=np.float32
        )

    #--------------------------------------------------------------------------
    # Some helper properties

    @property
    def player_died(self):
        return self.game.player.health <= 0
    
    @property
    def level_complete(self):
        return self.game.level_complete
    
    @property
    def player_stalled(self):
        return self.stall_counter >= MAX_STALL_STEPS
    
    @property
    def game_exhausted(self):
        return self.step_count >= MAX_EPISODE_STEPS

    #--------------------------------------------------------------------------
    # Required functions to be compatible with the base class

    def reset(self, *, seed=None, options=None) -> tuple:
        '''
        Resets the game environment for the beginning of another episode.
        '''

        # Initialize the current level
        super().reset(seed=seed)
        self.game.reset_world()
        self.game.load_current_level()

        # Tracks observation and reward values across steps
        self.reward = 0
        self.total_reward = 0
        self.stall_counter = 0
        self.step_count = 0
        player = self.game.player
        self.player_last_x = player.rect.x
        self.player_last_health = player.health
        enemies = self.game.groups['enemy']
        self.enemy_last_health = np.sum([e.health for e in enemies])
        items = self.game.groups['item']
        self.items_last_count = len(items)

        # Only play music if a human is watching
        if self.render_mode == 'human':
            pygame.mixer.music.play(-1)

        # Initialize variables that are important for debugging
        self.info = {
            'player_health': player.health,
            'player_health_lost': 0,
            'stall_counter': 0,
            'player_movement': 0,
            'enemy_damage': 0,
            'ammo': player.ammo,
            'grenade': player.grenades,
            'ammo_ready': False,
            'grenade_ready': False,
            'items_collected': 0
        }

        # Return the initial game state
        self.obs = self._get_observation()
        return self.obs, self.info


    def step(self, action) -> tuple:
        '''
        Agent performs a single action in the game environemnt.
        '''

        # Execute the given action in the game environment
        controller = self._action_to_controller(action)
        self.game.update(controller)
        self.step_count += 1

        # Calculate a new observation and reward the player
        self.info = self._update_debug_info()
        self.reward = self._calculate_reward(controller)
        self.total_reward += self.reward
        self.obs = self._get_observation()
        terminated = self.level_complete or self.player_died
        truncated = (self.player_stalled or self.game_exhausted)
        return (self.obs, self.reward, terminated, truncated, self.info)


    def render(self) -> np.ndarray | None:
        ''' 
        Visually renders a single frame so that viewers can watch the agent
        play the game.
        '''

        # Blit and display the entire screen for humans
        if self.render_mode == 'human':
            self.game.draw()
            draw_huds_info(self.screen, self.total_reward, self.reward, self.info)
            pygame.display.update()
            return

        # Calculate the frame and return it without displaying
        # Transpose from PyGame to Gymnasium (W,H,RGB --> H,W,RGB)
        elif self.render_mode == 'rgb_array':
            self.game.draw()
            frame = pygame.surfarray.array3d(self.screen)
            return np.transpose(frame, (1, 0, 2))
        
        # Do nothing if rendering is disabled
        else:
            return


    def close(self):
        '''
        Releases resources and shuts down the Pygame subsystems.
        '''        
        global font
        font = None
        pygame.quit()

    #--------------------------------------------------------------------------
    # Internal functions supporting everything else in the class

    def _action_to_controller(self, action) -> GameController:
        '''
        Converts an action (just an integer) to a game controller object.
        '''
        
        controller = GameController()
        if action == 0: pass # idle; no keys pressed
        elif action == 1: controller.mleft = True
        elif action == 2: controller.mright = True
        elif action == 3: controller.jump = True
        elif action == 4: controller.jump = controller.mleft = True
        elif action == 5: controller.jump = controller.mright = True
        elif action == 6: controller.shoot = True
        elif action == 7: controller.throw = True
        return controller


    def _update_debug_info(self) -> dict:
        '''
        Tracks changes in the game for debugging and episode truncation.
        These statistics are not automatically observations or rewards.
        '''
        player = self.game.player
        enemies = self.game.groups['enemy']
        items = self.game.groups['item']

        player_health_change = self.player_last_health - player.health
        self.player_last_health = player.health

        player_xpos_change = player.rect.x - self.player_last_x
        if player_xpos_change == 0:
            self.stall_counter += 1
        else:
            self.stall_counter = 0
        self.player_last_x = player.rect.x

        enemy_health = np.sum([e.health for e in enemies])
        enemy_health_change = self.enemy_last_health - enemy_health
        self.enemy_last_health = enemy_health

        item_count = len(items)
        item_count_change = self.items_last_count - item_count
        self.items_last_count = item_count

        return {
            'player_health': player.health,
            'player_health_lost': max(0, player_health_change),
            'player_movement': player_xpos_change,
            'stall_counter': self.stall_counter,
            'enemy_damage': enemy_health_change,
            'ammo': player.ammo,
            'grenade': player.grenades,
            'ammo_ready': player.shoot_time > player.shoot_delay,
            'grenade_ready': player.throw_time > player.throw_delay,
            'items_collected': item_count_change
        }


    def _calculate_reward(self, controller) -> float:
        '''
        Calculates the reward for the action just performed.
        This is a simple starting point for designing a reward system.
        '''
        cumulative_reward = 0.0

        # Penalize loss of player health.
        cumulative_reward -= 2 * self.info['player_health_lost']

        # Reward or penalize terminal outcomes.
        if self.player_died:
            cumulative_reward -= 1000
        if self.level_complete:
            cumulative_reward += 1000

        # TODO: Design additional rewards and penalties.

        return float(cumulative_reward)


    def _get_observation(self) -> np.ndarray:
        '''
        Returns the observations available to the reinforcement learning agent.
        Keep the observation space bounds consistent with these values.
        '''
        p = self.game.player

        # Player's basic stats
        obs = [p.health]

        # Closest enemy and exit
        obs += self._get_closest_enemy_info()  # [facing_player, dx, dy]
        obs += self._get_closest_exit_info()   # [dx, dy]

        # TODO: Design and add additional observations.

        return np.array(obs, dtype=np.float32)


    def _get_closest_enemy_info(self):
        '''
        Returns a three element list [facing_player, dx, dy] describing the
        closest enemy to the player. For the closest enemy, dx and dy are
        relative to the player and are measured in pixels. If the cloest enemy
        is facing toward the player then facing_player will be 1 (0 otherwise). 
        Enemies outside of MAX_OBSERVATION_DISTANCE are ignored.

        If there are no enemies in range then the function returns the default
        value of [0, MAX_OBSERVATION_DISTANCE, MAX_OBSERVATION_DISTANCE].
        '''

        min_dist = float('inf')
        max_dist = MAX_OBSERVATION_DISTANCE
        closest_enemy_info = [0, max_dist, max_dist]

        # Must iterate through every enemy to find the closest
        for enemy in self.game.groups['enemy']:
            if not enemy.is_alive:
                continue

            # Total distance to the player (Manhattan Distance)
            dx = enemy.rect.centerx - self.game.player.rect.centerx
            dy = enemy.rect.centery - self.game.player.rect.centery
            dist = abs(dx) + abs(dy)

            # Ignore enemies that are far away
            if dist > max_dist:
                continue

            # This would be the closest enemy so far
            if dist < min_dist:
                if ((enemy.direction == Direction.LEFT
                        and enemy.rect.centerx > self.game.player.rect.centerx)
                    or (enemy.direction == Direction.RIGHT
                        and enemy.rect.centerx < self.game.player.rect.centerx)):
                    is_facing = 1
                else:
                    is_facing = 0

                # Save this info before moving on to the next enemy
                closest_enemy_info = [is_facing, dx, dy]
                min_dist = dist

        return closest_enemy_info


    def _get_closest_exit_info(self):
        '''
        Returns a two element list [dx, dy] describing the distance to the exit
        in pixels. Technically, there could be more than one exit, so this will
        be the closest exit tile.

        If there are no exits then the function returns the default
        value of [MAX_OBSERVATION_DISTANCE, MAX_OBSERVATION_DISTANCE].
        The returned distances are clipped to the observation bounds.
        '''

        min_dist = float('inf')
        max_dist = MAX_OBSERVATION_DISTANCE
        closest_exit_info = [max_dist, max_dist]

        # Must iterate through every exit to find the closest one
        for exit_tile in self.game.groups['exit']:
            dx = exit_tile.rect.centerx - self.game.player.rect.centerx
            dy = exit_tile.rect.centery - self.game.player.rect.centery
            dist = abs(dx) + abs(dy)

            # This would be the closest exit so far
            if dist < min_dist:
                min_dist = dist
                closest_exit_info = [dx, dy]

        return np.clip(closest_exit_info, -max_dist, max_dist).tolist()


# Register the environment
register(id=ShooterEnv.ENV_NAME,
         entry_point='shooter_env:ShooterEnv',
         max_episode_steps=MAX_EPISODE_STEPS)
