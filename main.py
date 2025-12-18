#!/usr/bin/env python

import os
import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

import torch 
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST
from sklearn.decomposition import PCA


transform = transforms.Compose(
    [
        transforms.Resize((32,32)),
        transforms.ToTensor()
    ]
)

train_set = MNIST("./data",train=True, transform=transform, download=True)
test_set = MNIST("./data",train=False, transform=transform)


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"backend: {device}")


class VanillaAutoEncoder(nn.Module):
    def __init__(self, bottleneck_size=2):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(32*32, 128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Linear(32, bottleneck_size)
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_size, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 32*32),
            nn.Sigmoid()
        )

    def forward_enc(self, x):
        return self.encoder(x)

    def forward_dec(self, enc):
        x = self.decoder(enc)
        return x.reshape(-1,1,32,32)

    def forward(self, x):
        batch, channels, height, width = x.shape

        x=x.flatten(1)
        enc = self.forward_enc(x)
        reconstruction = self.forward_dec(enc)

        return enc, reconstruction



def train_model(model,
         train_set,
         test_set,
         batch_size,
         train_epochs,
         eval_epochs):
    model = model.to(device)

    trainloader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=8)
    testloader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=8)

    optimizer = optim.Adam(model.parameters(), lr=0.0005)

    train_losses = []
    eval_losses = []

    encoded_data_per_eval = []

    train = True
    step_counter = 0



    for step_counter in tqdm(range(train_epochs), "Progress"):
        train_loss = []
        eval_loss = []
        for images, labels in trainloader:
            optimizer.zero_grad()

            images = images.to(device)

            encoded, reconstruction = model(images)

            loss = torch.mean((images - reconstruction)**2)
            train_loss.append(loss.item())

            loss.backward()
            optimizer.step()

        if step_counter % eval_epochs == 0:
            model.eval()

            encoded_evaluations = []

            for images, labels in testloader:
                with torch.no_grad():
                    images = images.to(device)
                encoded, reconstruction = model(images)
                loss = torch.mean((images - reconstruction)**2)
                eval_loss.append(loss.item())

                encoded, labels = encoded.cpu().flatten(1), labels.reshape(-1,1)
                encoded_evaluations.append(torch.cat((encoded,labels),axis=-1))

            encoded_data_per_eval.append(torch.concatenate(encoded_evaluations).detach())

            model.train()

            train_loss = np.mean(train_loss)
            eval_loss = np.mean(eval_loss)

            train_losses.append(train_loss)
            eval_losses.append(eval_loss)

            print(f"epoch: {step_counter}/{train_epochs}Training loss: {train_loss}    Evaluation loss: {eval_loss}")

    encoded_data_per_eval = [np.array(i) for i in encoded_data_per_eval]

    return model, train_losses, eval_losses, encoded_data_per_eval



model = VanillaAutoEncoder(bottleneck_size=4)
model, train_losses, eval_losses, encoded_data_per_eval = train_model(model, train_set, test_set, 4096, 500, 10)



