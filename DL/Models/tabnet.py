from pytorch_tabnet.tab_model import TabNetClassifier

def create_tabnet_model(n_d,n_a,n_steps,input_dim ,output_dim):
    tabnet = TabNetClassifier(n_d=n_d,n_a=n_a,n_steps=n_steps,input_dim=input_dim ,output_dim=output_dim,seed=42,gamma=1.5)
    return tabnet