# Main API Description

## 'preference(preference_type, a, b, ...)'

Computes the single-criterion preference degree between two values. The result is always bounded between 0 and 1.

Available preference functions:

- 'usual'
- 'u_shape'
- 'v_shape'
- 'level'
- 'linear'
- 'gaussian'

The 'maximize' parameter controls the orientation of the criterion. If 'maximize=True', higher values are preferred. If 'maximize=False', lower values are preferred.

## 'Promethee(criteria, weights)'

Implements the PROMETHEE II method. Its main method is:

'''python
result = model.flows(alternatives)
'''

It returns a 'FlowResult' object containing:

- 'phi_plus'
- 'phi_minus'
- 'phi'
- 'ranking()'

## 'GLNFSorter(criteria, weights, profiles, category_names)'

Implements the GLNF Sorting method. For 'K' ordered categories, it requires 'K + 1' limiting profiles.

'''python
result = sorter.run(alternatives)
'''

It returns a 'GLNFResult' object containing:

- 'global_assignment'
- 'final_assignment'
- 'phi1'
- 'phi2'
- 'phi3'
- 'profile_flows'
- 'category_counts()'

## 'compute_sils(phi, assignment, category_order, profile_ids)'

Computes SILS in order to evaluate the quality of a category assignment.

It returns a 'SILSResult' object containing:

- 'per_item'
- 'u', 'h', 'l'
- 'centroids'
- 'mean_abs'
- 'mean_signed'
- 'outside_limits'
- 'direction'