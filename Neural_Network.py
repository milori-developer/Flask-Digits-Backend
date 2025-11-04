import numpy as np

class Neural_network:
    '''
    Establishes input layer size from input data features
    '''

    def __init__(self, topography=[], input_data =[], learning_rate=0.01):
        features = input_data.shape[1]  # infer input layer size from input data features
        self.topography = topography
        self.topography.insert(0, features)  # attach input layer node count(features)
        self.number_of_layers = len(topography)
        self.learning_rate = learning_rate

        # prepare parameter caches
        self.weights = {}
        self.biases = {}
        self.node_net_input = {}
        self.node_outputs = {}
        self.grads = {}
        self.deltas = {}

        if len(self.topography) > 1:
            for layer in range(1, len(self.topography), 1):
                layer_key = 'layer{}'.format(layer)
                self.weights[layer_key] = np.random.random(
                    size=(self.topography[layer - 1], self.topography[layer])) / 100.
                #                self.weights[layer_key] = np.zeros((self.topography[layer - 1], self.topography[layer]))

                self.biases[layer_key] = np.zeros((self.topography[layer], 1))

    def set_batch(self, input_data=np.mat([]), targets=np.mat([])):
        self.input_data = input_data
        self.targets = targets

    '''
    Forward propagation
    '''

    def forward(self, batch_input_data):
        layer_input = batch_input_data  # initial => input layer
        self.node_outputs['layer0'] = layer_input
        for layer in range(1, len(self.topography), 1):
            # derive previous,current and next layers' 'key' / 'id'
            layer_key = 'layer{}'.format(layer)
            weights = self.weights[layer_key]

            biases = self.biases[layer_key]
            # print('weights', self.weights, 'biases', biases)

            # calculate the net inputs to each node and cache the results

            net_node_inputs = np.matmul(layer_input, weights) + np.transpose(biases)
            self.node_net_input[layer_key] = net_node_inputs

            # select the appropriate activation function and cache node outputs
            if layer == len(self.topography) - 1:
                network_output = self.activation(net_node_inputs, activation_function='softmax')
                self.node_outputs[layer_key] = network_output
            else:
                # cache new inputs for next layer from previous layer's output
                layer_input = self.activation(net_node_inputs, activation_function='tanh')
                self.node_outputs[layer_key] = layer_input
        # return network output

        return network_output

    def fit(self, input_data):
        return self.forward(input_data)

    def deriv_activation(self, x, activation_function='sigmoid'):
        if activation_function == 'tanh':
            tanh_x = np.tanh(x)
            tanh_x_sq = np.multiply(tanh_x, tanh_x)
            return 1 - tanh_x_sq
        elif activation_function == 'relu':
            return x
        else:  # sigmoid default
            sigmoid_deriv = np.multiply(x, (1 - x))
            return sigmoid_deriv

    def activation(self, x, activation_function='sigmoid'):
        if activation_function == 'tanh':
            return np.tanh(x)
        elif activation_function == 'relu':
            return np.multiply(x > np.zeros((x.shape)), x)
        elif activation_function == 'softmax':
            return np.exp(x) / np.sum(np.exp(x), axis=1)
        else:  # sigmoid default
            return np.exp(x) / (np.exp(x) + 1.)

    '''
    This function calculates the error gradients at each node. It is executed after each 4wd prop.
    '''

    def delta_grads(self):
        try:

            num_layers = len(self.topography)
            for layer_idx in range(num_layers, 1, -1):
                layer_key = "layer{}".format(layer_idx - 1)
                next_layer_key = "layer{}".format(layer_idx)
                mat = None
                for node_idx in range(self.node_outputs[layer_key].shape[1]):
                    if layer_idx == num_layers:
                        #                        x_entropies = np.multiply(np.log(self.node_outputs[layer_key]), self.targets)
                        #                        output_error = -np.sum(x_entropies, axis=1)
                        output_error = np.subtract(self.node_outputs[layer_key], self.targets)

                        mat = np.mat(output_error)

                    else:
                        net_input_deriv = self.deriv_activation(self.node_net_input[layer_key][:, node_idx],
                                                                activation_function='tanh')  # move to 4wd prop
                        next_layer_weights = self.weights[next_layer_key][node_idx, :]
                        num_of_next_layer_nodes = len(next_layer_weights)
                        # grads = [next_layer_weights[i] * self.deltas[next_layer_key][:,i] for i in range(num_of_next_layer_nodes)]
                        total_grads = None
                        for i in range(num_of_next_layer_nodes):
                            if i == 0:
                                total_grads = next_layer_weights[i] * self.deltas[next_layer_key][:, i]
                            else:
                                total_grads = np.concatenate(
                                    (total_grads, next_layer_weights[i] * self.deltas[next_layer_key][:, i]), axis=1)

                        total_grads_layer = np.sum(total_grads, axis=1)
                        delta_node = np.multiply(net_input_deriv, total_grads_layer)
                        if node_idx == 0:
                            mat = np.mat(delta_node)
                        else:
                            mat = np.concatenate((mat, delta_node), axis=1)
                self.deltas[layer_key] = mat
        except Exception as inst:
            print(type(inst))
            print(inst.args)

    def weight_grads(self):
        for layer_idx in range(1, len(self.topography), 1):
            layer_key = "layer{}".format(layer_idx)
            prev_layer_key = "layer{}".format(layer_idx - 1)

            weights = self.weights[layer_key]
            for to_idx in range(weights.shape[1]):
                curr_bias = self.biases[layer_key][to_idx]
                error_bias_derivs = self.deltas[layer_key][:, to_idx]
                dE_dCurrBias = np.sum(error_bias_derivs, axis=0)
                self.biases[layer_key][to_idx] = curr_bias - self.learning_rate * dE_dCurrBias

                for from_idx in range(weights.shape[0]):
                    curr_weight = weights[from_idx, to_idx]
                    error_weight_derivs = np.multiply(self.node_outputs[prev_layer_key][:, from_idx],
                                                      self.deltas[layer_key][:, to_idx])
                    dE_dCurrWeight = np.sum(error_weight_derivs, axis=0)
                    new_weight = curr_weight - self.learning_rate * dE_dCurrWeight
                    self.weights[layer_key][from_idx, to_idx] = new_weight

    def accuracy(self, full_network_output, target_classes):
        classes = np.argmax(target_classes, axis=1)
        predicted_classes = np.argmax(full_network_output, axis=1).flatten()
        return np.sum((classes == predicted_classes) * 1, axis=1) / len(classes)
