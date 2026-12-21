Exercice 11- 

Ne pas reinitialiser les index permet de comparer les differents dataset entre eux. La donnee d'index i ne doit etre presente que dans un seul dataset.



Exercice 12 - 



A-  
mean:   
\- tool calls : 6   
\- token consumption : 6000

B-  
variance: 

- tool calls : 8
- token consumption: 8000000

C-   
ecart-type

- tool-calls: 2.83
- token consumption: 2828,43

D-  Zb = 0,707

E- Ze = 0,707

F- 11.878

G- les deux features ont exactement la meme valeur standardisee et augmentent en meme temps.



Exercice 13- **Edge case**  

Une feature constante a une variance nulle donc un ecart-type nul. Par consequent, on ne peut pas observer d'augmentation ou de baisse correlee avec une autre feature.  

Exercice 14 - PyTorch Tensor Prep

Si nous joignions les labels aux features d'entrainement, les parametres serait dependant du comportement du label. Le comportement du modele serait alors fausse.



Exercice 15 - questions de securite  

1. **Pipeline A (Clean)** : `Clean avant` et `Clean après` sont strictement identiques (y compris sur le *probe sample*). Les paramètres du scaler et les représentations ne dépendent jamais du test set.
2. **Pipeline B (Leaky)** : le shift de `+50000` sur le test set seul modifie la moyenne (`+7500`) et l'écart-type globaux du scaler, ce qui décale les représentations du **training set** (`Training feature mean < 0`, `Training feature std < 1`) et change la valeur standardisée de `token_consumption` pour la même observation fixe (`10000` passe de `-0.071273` à `-0.418396`).
3. Comme la formule est : x\_(scaled) = (x - mean)/(scale)

   Dès que mean ou scale change (comme dans le pipeline Leaky où le test set modifie la moyenne et l'écart-type), la valeur standardisée change pour exactement la même donnée brute x.
4. la consommaion de token n'est plus une valeur uniformiser de moyenne 0 et std 1 donc l'entrainement se retrouve faussee.
5. uniquement un fuite d'information
6. train test contamination



Validation theorique

Partie A -

1. En calculant une somme ponderee avec une features sur une autre echelle que les autres, sont influence sur la valeur final a trop d'impact sur le resulat. C'est pourquoi on uniformise avant de calculer la somme ponderee.
2. non
3. le validation set intervient dans la phase de training pour definir les hyperparametre. le test set n'est jamais utilise en training.
4. ???
5. NON ! le test set ne doit pas etre standardise!

Partie B - 



6. val et test ne doivent pas etre `fit`
7. le scaler cotient la moyenne et var du test set
8. puisque le developper utilise une partition differente pour chaque scaler
9. Décalage entre le modèle et le scaler déployé : le scaler sauvegardé contient les paramètres de X\_test, pas ceux de X\_train sur lesquels le modèle a été entraîné
10. Changer de developpeur :D 



Question bonus: 

- non L'augmentation de tool call et de consommation de token  est est du au changement. 
- la fonction de fit n'est plus adapter puisque la moyenne  de tool_call et la consommation de token est decale. 
- je regarderais le taux de faux positif.