import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_model
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition import ExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.utils.transforms import normalize, unnormalize

class BayesianOptimizer:
    """
    Manages the Bayesian Optimization loop using BoTorch.
    """

    def __init__(self, objective_function, bounds, initial_data: pd.DataFrame = None, initial_points=5, device="cpu"):
        """
        Initializes the optimizer.

        Args:
            objective_function: The function to be optimized. It should accept
                                named arguments corresponding to the parameter names.
            bounds (torch.Tensor): A [2, D] tensor specifying the min/max for each
                                   of the D input parameters.
            initial_data (pd.DataFrame): Previously collected data to start from.
            initial_points (int): The number of initial random points to evaluate if
                                  no initial_data is provided.
            device (str): The torch device to use ('cpu' or 'cuda').
        """
        self.objective_function = objective_function
        self.bounds = bounds
        self.initial_data = initial_data
        self.initial_points = initial_points
        self.device = torch.device(device)
        self.dtype = torch.double

        self.train_x = None
        self.train_y = None

        self._initialize()

    def _objective_wrapper(self, x: torch.Tensor, param_names: list) -> torch.Tensor:
        """
        A wrapper to evaluate the user's Python function using a torch tensor.
        BoTorch works with maximization, so we negate the output of functions
        that are typically minimized (like Branin).
        """
        params = {name: val.item() for name, val in zip(param_names, x.squeeze(0))}
        # We negate the result because BoTorch maximizes, and Branin is a minimization problem.
        result = -self.objective_function(**params)
        return torch.tensor([[result]], device=self.device, dtype=self.dtype)

    def _initialize(self):
        """
        Generates initial training data, either from provided data or by random sampling.
        """
        param_names = [p['name'] for p in self.objective_function.metadata['parameters']]

        if self.initial_data is not None and not self.initial_data.empty:
            # Use provided data
            # Ensure columns are in the correct order
            x_df = self.initial_data[param_names]
            y_df = self.initial_data['objective']

            self.train_x = torch.tensor(x_df.values, device=self.device, dtype=self.dtype)
            # Negate objective because BoTorch maximizes
            self.train_y = torch.tensor(y_df.values, device=self.device, dtype=self.dtype) * -1
        else:
            # Generate random initial points if no data is provided
            initial_x = torch.rand(self.initial_points, self.bounds.size(1), device=self.device, dtype=self.dtype)
            initial_x = unnormalize(initial_x, self.bounds)

            initial_y = torch.cat(
                [self._objective_wrapper(x.unsqueeze(0), param_names) for x in initial_x]
            ).squeeze(1)

            self.train_x = initial_x
            self.train_y = initial_y

    def run_optimization(self, num_iterations: int):
        """
        Executes the main Bayesian Optimization loop.
        """
        param_names = [p['name'] for p in self.objective_function.metadata['parameters']]

        for iteration in range(num_iterations):
            # 1. Fit a Gaussian Process (GP) model
            normalized_train_x = normalize(self.train_x, self.bounds)
            model = SingleTaskGP(normalized_train_x, self.train_y.unsqueeze(-1))
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            fit_gpytorch_model(mll)

            # 2. Define an acquisition function (Expected Improvement)
            acq_function = ExpectedImprovement(
                model=model,
                best_f=self.train_y.max(),
            )

            # 3. Optimize the acquisition function to get the next candidate point
            candidate, _ = optimize_acqf(
                acq_function=acq_function,
                bounds=torch.stack([torch.zeros_like(self.bounds[0]), torch.ones_like(self.bounds[1])]), # Search in the normalized [0, 1] space
                q=1, # Number of candidates to generate
                num_restarts=5,
                raw_samples=20,
            )

            # Unnormalize the candidate point to the original search space
            new_x = unnormalize(candidate.detach(), self.bounds)

            # 4. Evaluate the objective function at the new point
            new_y = self._objective_wrapper(new_x, param_names).squeeze(0)

            # 5. Append new data to the training set
            self.train_x = torch.cat([self.train_x, new_x])
            self.train_y = torch.cat([self.train_y, new_y])

            print(f"Iteration {iteration + 1}/{num_iterations}: Best value so far = {-self.train_y.max().item():.4f}")

        # Return the collected data (un-negating the objective values)
        history_df = pd.DataFrame(
            self.train_x.cpu().numpy(),
            columns=param_names
        )
        history_df['objective'] = -self.train_y.cpu().numpy()

        return history_df
