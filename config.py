from pathlib import Path


class StateParams:
    STATE_DIM = 4
    ACTION_DIM = 3
    INNER_DIM = 64

STATE_KEYS = ("pos", "ang-pos", "vel", "ang-vel")



class EnviormentParams:
    INIT_RANGE = 0.05


class DQNParams:
    EPSILON_START = 1.0
    EPSILON_END = 0.1
    BUFFER_SIZE = 1000000
    BATCH_SIZE = 32
    GAMMA = 0.99
    TARGET_UPDATE_FREQ = 1000
    EPSILON_DECAY_STEPS = 1_000_000

class TrainingParams:
    LEARNING_FREQ = 4


class ResultsParams:
    RESULTS_DIR = Path("results")   # relative: run from the project root
    EVAL_EVERY = 10
    EVAL_EPISODES = 10