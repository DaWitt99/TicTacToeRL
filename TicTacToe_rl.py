import random
import numpy as np
import tensorflow as tf
from collections import deque
from TicTacToe import TicTacToe

def sample_memory(memory, size):
    indices = np.random.randint(low=0,high=len(memory)-1, size=size)
    mems = [memory[idx] for idx in indices]
    return [np.array([mem[mem_id] for mem in mems]) for mem_id in range(6)]

def epsilon_greedy_policy(epsilon, model, state):
    if random.random() < epsilon:
        choice = random.choice(np.argwhere(state[:-1] == 0))
        return choice[0]
    else:
        Q_vals = model.predict([state])
        mask = np.where(state[:-1] <= 0, state[:-1], -8000)
        print(mask, Q_vals, Q_vals+mask, np.argmax(Q_vals+mask))
        return np.argmax(Q_vals+mask)

def play_one_step(epsilon, model, game):
    state = game.get_state()
    action = epsilon_greedy_policy(epsilon, model, state)

    next_state,done,truncated = game.make_move(action,state[-1])
    reward = done
    move_memory.append([state, action, reward, next_state, done, truncated])
    return next_state, reward, done, truncated

def training_step(memory, model, size=32, discount=0.99, loss_fn = tf.keras.losses.MSE, optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001)):
    memories = sample_memory(memory, size)
    states, actions, rewards, next_states, dones, truncateds = memories
    next_Q_vals = model.predict(next_states, verbose=0)
    max_next_Q_vals = np.max(next_Q_vals)
    target_Q_vals = rewards.reshape(-1,1) + discount * max_next_Q_vals
    mask = tf.one_hot(actions, depth=9)
    with tf.GradientTape() as tape:
        all_Q_vals = model(states, verbose=0)
        Q_vals = tf.reduce_sum(all_Q_vals*mask, axis=1, keepdims=True)
        loss = loss_fn(target_Q_vals, Q_vals)

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

def training_loop(episodes, model, memory):
    for episode in range(episodes):
        game = TicTacToe(3)
        for _ in range(5):
            epsilon = max(1-episode/50, 0.1)

            player = game.get_state()[-1]
            next_state, reward, done, truncated = play_one_step(epsilon, model, game)
            print("EPISODE",episode,"PLAYER",player,"\n STATE \n",
                  next_state[:3], '\n', next_state[3:6], '\n',next_state[6:9], '\n',
                  "REWARD", int(reward), "DONE", done, "TRUNCATED", truncated)

            if done:
                memory[-2][2] = -1
                break
            if truncated:
                break

            player = game.get_state()[-1]
            next_state, reward, done, truncated = play_one_step(epsilon, model, game)
            print("EPISODE", episode, "PLAYER", player, "\n STATE \n",
                  next_state[:3], '\n', next_state[3:6], '\n', next_state[6:9], '\n',
                  "REWARD", int(reward), "DONE", done, "TRUNCATED", truncated)

            if done:
                memory[-2][2]=-1
                break
            if truncated:
                break
        if episode > 50:
            training_step(memory, model,32)


TTT_model_v1 = tf.keras.Sequential([
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(9)
])

move_memory = deque(maxlen=4000)
training_loop(10000, TTT_model_v1, move_memory)
