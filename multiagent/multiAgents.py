# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        legalMoves = gameState.getLegalActions()

        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        score = successorGameState.getScore()

        foodList = newFood.asList()
        if foodList:
            minFoodDist = min(manhattanDistance(newPos, food) for food in foodList)
            score += 1.0 / minFoodDist

        for ghostState, scaredTime in zip(newGhostStates, newScaredTimes):
            ghostDist = manhattanDistance(newPos, ghostState.getPosition())
            if scaredTime > 0:
                score += 1.0 / (ghostDist + 1)
            else:
                if ghostDist < 2:
                    score -= 1000

        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        numAgents = gameState.getNumAgents()

        def minimax(state, agentIndex, depth):
            """
            Recursive minimax helper.

            agentIndex : whose turn it is (0=Pacman, 1..n=ghosts)
            depth      : remaining *Pacman* turns to explore.
                         Decremented only when the last ghost has moved
                         and control returns to Pacman (one full ply done).
            """
            if state.isWin() or state.isLose() or depth == 0:
                return self.evaluationFunction(state)

            legalActions = state.getLegalActions(agentIndex)

            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth - 1 if nextAgent == 0 else depth

            successorValues = [
                minimax(state.generateSuccessor(agentIndex, a), nextAgent, nextDepth)
                for a in legalActions
            ]

            return max(successorValues) if agentIndex == 0 else min(successorValues)

        legalActions = gameState.getLegalActions(0)
        nextAgent = 1 % numAgents                         # 1, or 0 if no ghosts
        nextDepth = self.depth - 1 if nextAgent == 0 else self.depth

        return max(
            legalActions,
            key=lambda a: minimax(gameState.generateSuccessor(0, a), nextAgent, nextDepth)
        )

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        numAgents = gameState.getNumAgents()

        def alphaBeta(state, agentIndex, depth, alpha, beta):
            """
            alpha : best value the MAX player can already guarantee on the path
                    to root — a MIN node prunes when value ≤ alpha.
            beta  : best value the MIN player can already guarantee on the path
                    to root — a MAX node prunes when value ≥ beta.
            """
            if state.isWin() or state.isLose() or depth == 0:
                return self.evaluationFunction(state)

            legalActions = state.getLegalActions(agentIndex)
            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth - 1 if nextAgent == 0 else depth

            if agentIndex == 0:         
                value = float('-inf')
                for a in legalActions:
                    value = max(value,
                                alphaBeta(state.generateSuccessor(0, a),
                                          nextAgent, nextDepth, alpha, beta))
                    if value > beta:     
                        return value
                    alpha = max(alpha, value)
                return value

            else:                        
                value = float('inf')
                for a in legalActions:
                    value = min(value,
                                alphaBeta(state.generateSuccessor(agentIndex, a),
                                          nextAgent, nextDepth, alpha, beta))
                    if value < alpha:    
                        return value
                    beta = min(beta, value)
                return value

        legalActions = gameState.getLegalActions(0)
        nextAgent = 1 % numAgents
        nextDepth = self.depth - 1 if nextAgent == 0 else self.depth

        alpha, beta   = float('-inf'), float('inf')
        bestAction    = None
        bestValue     = float('-inf')

        for action in legalActions:
            value = alphaBeta(
                gameState.generateSuccessor(0, action),
                nextAgent, nextDepth, alpha, beta
            )
            if value > bestValue:
                bestValue  = value
                bestAction = action
            alpha = max(alpha, bestValue)   

        return bestAction

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        numAgents = gameState.getNumAgents()

        def expectimax(state, agentIndex, depth):
            """
            Two node types:
              - MAX node  (agentIndex == 0, Pacman)  : return max over successors
              - CHANCE node (agentIndex >= 1, ghost) : return uniform average
                over successors (ghosts choose uniformly at random)

            Depth semantics are identical to Q2/Q3: decrements only when the
            last ghost wraps back to Pacman (one full ply complete).
            """
            if state.isWin() or state.isLose() or depth == 0:
                return self.evaluationFunction(state)

            legalActions = state.getLegalActions(agentIndex)
            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth - 1 if nextAgent == 0 else depth

            successorValues = [
                expectimax(state.generateSuccessor(agentIndex, a), nextAgent, nextDepth)
                for a in legalActions
            ]

            if agentIndex == 0:
                return max(successorValues)
            else:
                return sum(successorValues) / len(successorValues)

        legalActions = gameState.getLegalActions(0)
        nextAgent = 1 % numAgents
        nextDepth = self.depth - 1 if nextAgent == 0 else self.depth

        return max(
            legalActions,
            key=lambda a: expectimax(gameState.generateSuccessor(0, a), nextAgent, nextDepth)
        )

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION:
    Five features layered on top of the base game score:

      1. Reciprocal distance to nearest food   — gradient toward pellets
      2. Remaining food count penalty          — urgency to clear the board
      3. Remaining capsule count penalty       — urgency to use power-ups
      4. Reciprocal distance to capsules       — soft attraction to them
      5. Ghost interaction:
           • scared ghost nearby  → strong reward  (hunt for +200 bonus)
           • active ghost ≤1 cell → hard penalty   (avoid death)
    """
    pos         = currentGameState.getPacmanPosition()
    food        = currentGameState.getFood()
    foodList    = food.asList()
    ghostStates = currentGameState.getGhostStates()
    scaredTimes = [g.scaredTimer for g in ghostStates]
    capsules    = currentGameState.getCapsules()

    score = currentGameState.getScore()

    if foodList:
        minFoodDist = min(manhattanDistance(pos, f) for f in foodList)
        score += 10.0 / minFoodDist

    score -= 4.0 * len(foodList)

    score -= 20.0 * len(capsules)
    for cap in capsules:
        score += 3.0 / (manhattanDistance(pos, cap) + 1)

    for ghostState, scaredTime in zip(ghostStates, scaredTimes):
        ghostDist = manhattanDistance(pos, ghostState.getPosition())

        if scaredTime > 0:
            score += 150.0 / (ghostDist + 1)
        else:
            if ghostDist < 2:
                score -= 1000.0

    return score

better = betterEvaluationFunction
