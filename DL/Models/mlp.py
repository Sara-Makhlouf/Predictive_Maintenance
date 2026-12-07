import torch
import torch.nn as nn

class MLP(nn.Module):
 
 def __init__(self):
   super().__init__()
   self.l1=nn.Linear(8,64)
   self.l2 = nn.Linear(64,32)
   self.relu=nn.ReLU()
   self.l3 =nn.Linear(32,1)
   self.dropout=nn.Dropout(0.2)
 
 def forward(self,x):
   x = self.l1(x)
   x=self.relu(x)
   x= self.l2(x)
   x = self.relu(x)
   x = self.dropout(x)
   x = self.l3(x)
   return x