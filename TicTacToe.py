import numpy as np

class TicTacToe:
    def __init__(self, size):
        self.size = size
        self.board = [[0]*size for _ in range(size)]
        self.next_to_move = 1
        self.running = 1
        self.winner = 0

    def make_move(self, action, player):
        row = action//3
        col = action%3
        print(action,row,col)
        if self.is_move_valid(row, col, player):
            self.board[row][col] = player

            if player == 1:
                self.next_to_move = 2
            else:
                self.next_to_move = 1

            game = self.is_game_over(player)
            return self.get_state(),game[0], game[1]

        else:
            raise Exception

    def is_move_valid(self, row, col, player):
        if player == self.next_to_move:
            if self.board[row][col] == 0:
                return True
            else:
                return False
        else:
            return False

    def is_game_over(self, player):
        for i in range(self.size):
            streak = 0
            for j in range(self.size):
                if self.board[i][j] == player:
                    streak += 1
            if streak == self.size:
                self.running = 0
                return True, False

        for i in range(self.size):
            streak = 0
            for j in range(self.size):
                if self.board[j][i] == player:
                    streak += 1
            if streak == self.size:
                self.running = 0
                return True, False

        streak = 0
        for i in range(self.size):
            if self.board[i][i] == player:
                streak += 1

        if streak == self.size:
            self.running = 0
            return True, False

        streak = 0
        for i in range(self.size):
            if self.board[self.size-i-1][i] == player:
                streak += 1

        if streak == self.size:
            self.running = 0
            return True,False

        if len(np.argwhere(np.array(self.board)>=1)) == self.size*self.size:
            return False,True

        return False, False

    def get_state(self):
        return np.append(np.array(self.board).reshape(-1,1),self.next_to_move)

    def show_board(self):
        for i in range(self.size):
            for j in range(self.size):
                print(self.board[i][j], end='')
            print(' ')