import random as rnd
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

class SimpleBayesClassifier:

    def __init__(self, n_pos, n_neg):
        
        """
        Initializes the SimpleBayesClassifier with prior probabilities.

        Parameters:
        n_pos (int): The number of positive samples.
        n_neg (int): The number of negative samples.
        
        Returns:
        None: This method does not return anything as it is a constructor.
        """

        self.n_pos = n_pos
        self.n_neg = n_neg
        self.prior_pos = n_pos/(n_pos + n_neg)
        self.prior_neg = n_neg/(n_pos + n_neg)

    def fit_params(self, x, y, n_bins = 10):

        """
        Computes histogram-based parameters for each feature in the dataset.

        Parameters:
        x (np.ndarray): The feature matrix, where rows are samples and columns are features.
        y (np.ndarray): The target array, where each element corresponds to the label of a sample.
        n_bins (int): Number of bins to use for histogram calculation.

        Returns:
        (stay_params, leave_params): A tuple containing two lists of tuples, 
        one for 'stay' parameters and one for 'leave' parameters.
        Each tuple in the list contains the bins and edges of the histogram for a feature.
        """

        self.stay_params = [(None, None) for _ in range(x.shape[1])]
        self.leave_params = [(None, None) for _ in range(x.shape[1])]

        # INSERT CODE HERE
        a = 1
        
        for i in range(x.shape[1]):
            x_stay = x[y == 0,i]
            x_stay = x_stay[~np.isnan(x_stay)]

            x_leave = x[y == 1,i]
            x_leave = x_leave[~np.isnan(x_leave)]
            
            hist_stay, bin_edges_stay = np.histogram(x_stay,bins=n_bins)

            #print(bin_edges_stay)

            bin_edges_stay[0] = -np.inf
            bin_edges_stay[-1] = np.inf

            p_stay = (hist_stay + a)/(np.sum(hist_stay) + a*(len(bin_edges_stay) - 1))

            # if i == 25:
            #     print(np.sum(p_stay == 0))
            #     print(p_stay)
            
            self.stay_params[i] = (p_stay,bin_edges_stay)

            hist_leave, bin_edges_leave = np.histogram(x_leave,bins=n_bins)


            bin_edges_leave[0] = -np.inf
            bin_edges_leave[-1] = np.inf

            p_leave = (hist_leave + a)/(np.sum(hist_leave) + a*(len(bin_edges_leave) - 1))

            # if i == 25:
            #     print(np.sum(p_leave == 0))
            #     print(p_leave)

            self.leave_params[i] = (p_leave,bin_edges_leave)

        
        return self.stay_params, self.leave_params

    def predict(self, x, thresh = 0):

        """
        Predicts the class labels for the given samples using the non-parametric model.

        Parameters:
        x (np.ndarray): The feature matrix for which predictions are to be made.
        thresh (float): The threshold for log probability to decide between classes.

        Returns:
        result (list): A list of predicted class labels (0 or 1) for each sample in the feature matrix.
        """

        y_pred = []

        # INSERT CODE HERE

        p_stay = np.zeros(x.shape[0])
        p_leave = np.zeros(x.shape[0])

        for i in range(x.shape[1]):
            def bin_to_prob(bin : float,attrition = 0) -> float:
                if bin == 0: #handle กรณีเป็น Nan
                    return 1.00
                if attrition == 0:
                    # if i == 25:
                    #     print(self.stay_params[i][0][bin - 1])
                    return self.stay_params[i][0][bin - 1]
                else:
                    return self.leave_params[i][0][bin - 1]
            
            p_feature_i = np.vectorize(bin_to_prob)

            indices_stay = np.digitize(x[:,i],self.stay_params[i][1])

            indices_stay[np.isnan(x[:,i])] = 0

            # if i == 25:
            #     print(indices_stay)
            #     print(self.stay_params[i][0])
            #     print(np.log(self.stay_params[i][0]))
            #     print(p_feature_i(indices_stay))
            #print(i,np.sum(p_feature_i(indices_stay) == 0))

            p_stay += np.log(p_feature_i(indices_stay))

            indices_leave = np.digitize(x[:,i],self.leave_params[i][1])
            indices_leave[np.isnan(x[:,i])] = 0

            p_leave += np.log(p_feature_i(indices_leave,attrition = 1))

        arr = np.log(self.prior_pos) + p_leave - (np.log(self.prior_neg) + p_stay) > thresh

        arr = arr.astype(int) 

        y_pred = list(arr)

        return y_pred
    
    def fit_gaussian_params(self, x, y):

        """
        Computes mean and standard deviation for each feature in the dataset.

        Parameters:
        x (np.ndarray): The feature matrix, where rows are samples and columns are features.
        y (np.ndarray): The target array, where each element corresponds to the label of a sample.

        Returns:
        (gaussian_stay_params, gaussian_leave_params): A tuple containing two lists of tuples,
        one for 'stay' parameters and one for 'leave' parameters.
        Each tuple in the list contains the mean and standard deviation for a feature.
        """

        self.gaussian_stay_params = [(0, 0) for _ in range(x.shape[1])]
        self.gaussian_leave_params = [(0, 0) for _ in range(x.shape[1])]

        # INSERT CODE HERE

        for i in range(x.shape[1]):
            x_stay = x[y == 0,i]
            x_leave = x[y == 1,i]

            feature_value_stay = x_stay[~np.isnan(x_stay)]
            feature_value_leave = x_leave[~np.isnan(x_leave)]

            mean_stay = np.mean(feature_value_stay)
            std_stay = np.std(feature_value_stay)

            mean_leave = np.mean(feature_value_leave)
            std_leave = np.std(feature_value_leave)

            self.gaussian_stay_params[i] = (mean_stay,std_stay)
            self.gaussian_leave_params[i] = (mean_leave,std_leave)
        
        return self.gaussian_stay_params, self.gaussian_leave_params
    
    def gaussian_predict(self, x, thresh = 0):

        """
        Predicts the class labels for the given samples using the parametric model.

        Parameters:
        x (np.ndarray): The feature matrix for which predictions are to be made.
        thresh (float): The threshold for log probability to decide between classes.

        Returns:
        result (list): A list of predicted class labels (0 or 1) for each sample in the feature matrix.
        """

        y_pred = []

        # INSERT CODE HERE

        lg_p_all_stay = np.zeros(x.shape[0])
        lg_p_all_leave = np.zeros(x.shape[0])

        for i in range(x.shape[1]):
            feature_value = x[:,i]
            
            mean_stay = self.gaussian_stay_params[i][0]
            std_stay = self.gaussian_stay_params[i][1]

            p_stay = stats.norm(mean_stay, std_stay).pdf(feature_value)
            p_stay[np.isnan(p_stay)] = 1

            lg_p_all_stay += np.log(p_stay)

            mean_leave = self.gaussian_leave_params[i][0]
            std_leave = self.gaussian_leave_params[i][1]

            p_leave = stats.norm(mean_leave, std_leave).pdf(feature_value)
            p_leave[np.isnan(p_leave)] = 1

            lg_p_all_leave += np.log(p_leave)

        decisions = lg_p_all_leave + np.log(self.prior_pos) - (lg_p_all_stay + np.log(self.prior_neg)) > thresh

        decisions = decisions.astype(int) 

        y_pred = list(decisions)

        return y_pred
    
