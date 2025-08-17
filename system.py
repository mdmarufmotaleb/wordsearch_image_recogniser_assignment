"""Solution to the wordsearch assignment COM2004

By Maruf Motaleb
"""

from typing import List

import numpy as np
import scipy.linalg
from utils import utils
from utils.utils import Puzzle
from scipy.stats import multivariate_normal


# The required maximum number of dimensions for the feature vectors.
N_DIMENSIONS = 20


def load_puzzle_feature_vectors(image_dir: str, puzzles: List[Puzzle]) -> np.ndarray:
    """Extract raw feature vectors for each puzzle from images in the image_dir.

    Args:
        image_dir (str): Name of the directory where the puzzle images are stored.
        puzzle (dict): Puzzle metadata providing name and size of each puzzle.

    Returns:
        np.ndarray: The raw data matrix, i.e. rows of feature vectors.

    """
    return utils.load_puzzle_feature_vectors(image_dir, puzzles)


def reduce_dimensions(data: np.ndarray, model: dict) -> np.ndarray:
    """Reduce the dimensionality of a set of feature vectors down to N_DIMENSIONS.

    Args:
        data (np.ndarray): The feature vectors to reduce.
        model (dict): A dictionary storing the model data that may be needed.

    Returns:
        np.ndarray: The reduced feature vectors.
    """
    pca_reduction = pca_reduce_dimensions(data, model)

    return pca_reduction


def pca_reduce_dimensions(data: np.ndarray, model: dict) -> np.ndarray:
    """Reduce the dimensionality of a set of feature vectors down to N_DIMENSIONS via PCA.

    Args:
        data (np.ndarray): The feature vectors to reduce.
        model (dict): A dictionary storing the model data that may be needed.

    Returns:
        np.ndarray: The reduced feature vectors.
    """
    covx = np.cov(data, rowvar=0)
    N = covx.shape[0]

    # Computing first 20 principal components
    w, v = scipy.linalg.eigh(covx, eigvals=(N - N_DIMENSIONS, N - 1))
    v = np.fliplr(v) # 400x20

    # Performing dimensionality reduction
    reduced_data = np.dot((data - np.mean(data)), v)

    return reduced_data


def process_training_data(fvectors_train: np.ndarray, labels_train: np.ndarray) -> dict:
    """Process the labeled training data and return model parameters stored in a dictionary.

    Args:
        fvectors_train (np.ndarray): training data feature vectors stored as rows.
        labels_train (np.ndarray): the labels corresponding to the feature vectors.

    Returns:
        dict: a dictionary storing the model data.
    """

    #guassian_model = process_guassian(fvectors_train, labels_train)
    n_n_model = process_n_n(fvectors_train, labels_train)

    return n_n_model


def process_n_n(fvectors_train: np.ndarray, labels_train: np.ndarray) -> dict:
    """Process the labeled training data and return model parameters stored in a dictionary.

    Args:
        fvectors_train (np.ndarray): training data feature vectors stored as rows.
        labels_train (np.ndarray): the labels corresponding to the feature vectors.

    Returns:
        dict: a dictionary storing the training labels and its feature vectors
    """
    model = {}

    # Reduced dimensions: 1560x20
    fvectors_train_reduced = reduce_dimensions(fvectors_train, model)

    model["labels_train"] = labels_train.tolist()
    model["fvectors_train"] = fvectors_train_reduced.tolist()

    return model


def process_guassian(fvectors_train: np.ndarray, labels_train: np.ndarray) -> dict:
    """Process the labeled training data and return model parameters stored in a dictionary.

    Args:
        fvectors_train (np.ndarray): training data feature vectors stored as rows.
        labels_train (np.ndarray): the labels corresponding to the feature vectors.

    Returns:
        dict: a dictionary storing the training letters, labels, means, and variances
    """

    # Reduced dimensions: 1560x20
    fvectors_train_reduced = reduce_dimensions(fvectors_train, model)
    letters_train = []
    model = {}

    for letter in range(0, 25):

        fvector_train = []
        for fvectors in range(0, len(labels_train)):

            if (labels_train[fvectors] == chr(letter+65)):
                fvector_train.append(fvectors_train_reduced[fvectors])

        letters_train.append(np.array(fvector_train))

    letters_train = np.array(letters_train, dtype=object)
    letters_train_stacked = np.vstack(letters_train)

    means = []
    variances = []

    # Calculates the mean and variance of each letter
    for i in range(0, len(letters_train)):

        this_mean = np.mean(letters_train[i], axis=0)
        this_var = np.var(letters_train[i], axis=0)

        means.append(this_mean)
        variances.append(this_var)

    means = np.array(means)
    variances = np.array(variances)

    model["labels_train"] = labels_train.tolist()
    model["letters_train"] = letters_train_stacked.tolist()
    model["means"] = means.tolist()
    model["variances"] = variances.tolist()

    return model

def classify_squares(fvectors_test: np.ndarray, model: dict) -> List[str]:
    """Classifies the test sample via the chosen method

    Args:
        fvectors_train (np.ndarray): feature vectors that are to be classified, stored as rows.
        model (dict): a dictionary storing all the model parameters needed by your classifier.

    Returns:
        List[str]: A list of classifier labels, i.e. one label per input feature vector.
    """

    #guassian_classifier = guassian_classification(fvectors_test, model)
    n_n_classifier = n_n_classification(fvectors_test, model)

    return n_n_classifier

def n_n_classification(fvectors_test: np.ndarray, model: dict) -> List[str]:
    """Classifies the test sample by using the nearest neighbour classifier.
    Args:
        fvectors_train (np.ndarray): feature vectors that are to be classified, stored as rows.
        model (dict): a dictionary storing the training labels and its feature vectors
    Returns:
        List[str]: A list of classifier labels, i.e. one label per input feature vector.
    """

    fvectors_train = np.array(model["fvectors_train"])

    # Super compact implementation of nearest neighbour
    # (taken from lab classes week 6)
    x = np.dot(fvectors_test, fvectors_train.transpose())
    modtest = np.sqrt(np.sum(fvectors_test * fvectors_test, axis=1))
    modtrain = np.sqrt(np.sum(fvectors_train * fvectors_train, axis=1))
    dist = x / np.outer(modtest, modtrain.transpose())
    nearest = np.argmax(dist, axis=1)
    mdist = np.max(dist, axis=1)

    # Converts letters to numbers
    # A => 0, B=>1, etc...
    letters_to_numbers = []
    for letter in model["labels_train"]:
        letters_to_numbers.append(ord(letter)-65)

    label = (np.array(letters_to_numbers))[nearest]

    # Converts numbers to letters
    # 0 => A, 1 => B etc...
    numbers_to_letters = []
    for number in label:
        numbers_to_letters.append(chr(number+65))

    return numbers_to_letters


def guassian_classification(fvectors_test: np.ndarray, model: dict) -> List[str]:
    """Classifies the test sample by using a guassian distribution.
    Args:
        fvectors_train (np.ndarray): feature vectors that are to be classified, stored as rows.
        model (dict): a dictionary storing the training labels, its means and variances
    Returns:
        List[str]: A list of classifier labels, i.e. one label per input feature vector.
    """

    distributions = []
    pdfs = []

    # 0 to 25, i.e. for all the letters
    for i in range(0, len(model["means"])):

        this_mean = model["means"][i]
        this_var = model["variances"][i]

        this_dist = multivariate_normal(mean=this_mean, cov=np.diag(this_var))
        this_pdf = this_dist.pdf(fvectors_test)

        distributions.append(this_dist)
        pdfs.append(this_pdf)

    pdfs = np.array(pdfs)
    pdfs_stacked = np.vstack(pdfs)

    # Performing guassian classification
    index = np.argmax(pdfs_stacked, axis=0)

    # Converts numbers to letters
    # 0 => A, 1 => B etc...
    numbers_to_letters = []

    for number in index:
        numbers_to_letters.append(chr(number+66))

    return numbers_to_letters


def find_words(labels: np.ndarray, words: List[str], model: dict) -> List[tuple]:
    """Finds the words given in the label

    Args:
        labels (np.ndarray): 2-D array storing the character in each
            square of the wordsearch puzzle.
        words (list[str]): A list of words to find in the wordsearch puzzle.
        model (dict): The model parameters learned during training.

    Returns:
        list[tuple]: A list of four-element tuples indicating the word positions.
    """

    '''
    # These are for testing. Uncomment them to test this function.
    X = "X"
    words = ["ROLL", "BLOOMER", "BREADSTICK", "BROILED"]
    labels = [[X,X,X,X,X,X,X,X,X,X,X,X,X,X,X],
                 [X,X,X,X,X,X,X,X,X,X,X,X,X,X,X],
                 ['R','O','L','L',X,X,X,X,X,X,X,X,X,X,X],
                 [X,X,X,X,X,X,X,X,X,X,X,X,X,X,X],
                 [X,X,X,X,X,X,X,X,X,X,X,X,X,X,X],
                 [X,X,X,X,X,X,X,X,X,X,X,X,X,X,X],
                 [X,X,X,X,X,X,X,X,X,X,X,X,X,X,X],
                 [X,X,X,X,X,X,X,X,X,X,X,X,X,X,X],
                 [X,X,X,X,'B','L','O','O','M','E','R',X,X,X,X],
                 [X,X,X,X,X,X,X,X,X,X,X,X,X,X,'B'],
                 [X,X,X,X,X,X,X,X,X,X,X,X,X,'R',X],
                 ['O','I','R','B',X,X,X,X,X,X,X,X,'E',X,X],
                 [X,X,X,X,X,X,X,X,X,X,X,'A',X,X,X],
                 [X,X,X,X,X,X,X,X,X,X,'D',X,X,X,X],
                 [X,X,X,X,X,X,X,X,X,'S',X,X,X,X,X],
                 [X,X,X,X,X,X,X,X,'T',X,X,X,X,X,X],
                 [X,X,X,X,X,X,X,'I',X,X,X,X,X,X,X],
                 [X,X,X,X,X,X,'C',X,X,X,X,X,X,X,X],
                 [X,X,X,X,X,'K',X,X,X,X,X,X,X,X,X],
                 [X,X,X,X,'S',X,X,X,X,X,X,X,X,X,X],
                ]
    '''

    words_found = []

    rows = len(labels)
    columns = len(labels[0])

    # Iterates through every letter of the wordsearch
    for row in range(rows):
        for column in range(columns):
            for word in words:

                first_letter = word[0].upper()
                second_letter = word[1].upper()

                if (labels[row][column] == first_letter):
                    neighbours = search_neighbours(labels, second_letter, row, column)

                    for direction in neighbours:
                        result = search(
                            labels, word, 1, direction[0], direction[1], column, row)

                        if(result[0] == True):
                            words_found.append((column, row, result[1], result[2]))

    return words_found


def search(labels: np.ndarray, word, letter_index, x_direction, y_direction, initial_row, initial_column, next_row = -1, next_column = -1) -> (bool, int, int):

    '''Given a direction and the next letter to search for, 
    will recursively search in that direction until it cannot or the word is found

    Args:
        labels (np.ndarray): the 2-D wordsearch
        word (str): the word to be found
        letter_index (int): the index of the letter to be found in the word
        x_direction (int): indicates the horizontal direction to search*
        y_direction (int): indicates the vertical direction to search*
        initial_row (int): indicates the row of the first letter in the word
        initial_column (int): indicates the column of the first letter in the word
        next_row (int): indicates the row of the next letter in the word
        next_column (int): indicates the column of the next letter in the word

        * For the x and y directions respectively:
            -1 indicates left and down
            0 indicates no change in this direction
            1 indicates right and up

     Returns:
         (bool, int, int): if the word has been found and the coordinates of the final letter
     '''
    # If no more letters can be searched, the word has been found
    try:
        next_letter = word[letter_index].upper()

    except:
        return (True, next_row, next_column)

    try:
        # Coordinates of the next letter
        next_row = initial_row + x_direction*(letter_index)
        next_column = initial_column + y_direction*(letter_index)

        # Uses recursion to search the next letter in the same direction
        if (labels[next_y][next_row] == next_letter):
            result = search(
                labels, word, letter_index+1, x_direction, y_direction, initial_row, initial_column, next_row, next_column)
        else:
            return (False, -1, -1)

    # If the end of the wordsearch has been reached
    except:
        return (False, -1, -1)

    return result


def search_neighbours(labels: np.ndarray, next_letter: str, row: int, column: int) -> [(int, int)]:
    '''Searches the 8 neighbouring letters

    Args:
        labels (np.ndarray): the wordsearch
        next_letter (char): the next letter to find
        row (int): the row of the letter whos neighbours will be searched
        column (int): the column of the letter whos neighbours will be searched

    Returns:
        [(int, int)]: the directions to search for if the next letter has been found as one of the 8 neighbouring letters
    '''

    index = [-1, 0, 1]
    direction = []

    for x in index:
        for y in index:

            if(x==0):
                if(y==0):
                    continue
            try:
                # Searches the 8 neighbouring letters
                if(labels[row+x][column+y] == next_letter.upper()):
                    direction.append((y, x))
            except:
                pass

    return direction