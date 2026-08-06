# Descripción de la API principal

## 'preference(preference_type, a, b, ...)'

Calcula el grado de preferencia unicriterio entre dos valores. El resultado siempre queda acotado entre 0 y 1.

Tipos disponibles:

- 'usual'
- 'u_shape'
- 'v_shape'
- 'level'
- 'linear'
- 'gaussian'

El parámetro 'maximize' controla la orientación del criterio. Si 'maximize=True', un valor mayor es mejor. Si 'maximize=False', un valor menor es mejor.

## 'Promethee(criteria, weights)'

Implementa PROMETHEE II. Su método principal es:

'''python
result = model.flows(alternatives)
'''

Devuelve un objeto 'FlowResult' con:

- 'phi_plus'
- 'phi_minus'
- 'phi'
- 'ranking()'

## 'GLNFSorter(criteria, weights, profiles, category_names)'

Implementa GLNF Sorting. Para 'K' categorías ordenadas requiere 'K + 1' perfiles límite.

'''python
result = sorter.run(alternatives)
'''

Devuelve un objeto 'GLNFResult' con:

- 'global_assignment'
- 'final_assignment'
- 'phi1'
- 'phi2'
- 'phi3'
- 'profile_flows'
- 'category_counts()'

## 'compute_sils(phi, assignment, category_order, profile_ids)'

Calcula SILS para evaluar la calidad de una asignación de categorías.

Devuelve un objeto 'SILSResult' con:

- 'per_item'
- 'u', 'h', 'l'
- 'centroids'
- 'mean_abs'
- 'mean_signed'
- 'outside_limits'
- 'direction'
