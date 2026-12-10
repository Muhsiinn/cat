from os import path

from neuron import Network
import os

files = [files for files in os.listdir("./model/")]


def load(files):

    chars = " .,:;irsXA253hMHGS#9B&@"
    for file in files:
        network = Network.load(f"./model/{file}")
        for y in range(0, 100, 2):
            for x in range(0, 100, 2):
                pred = network.forward([(x / 99), (y / 99)])[0]
                index = int(pred * (len(chars) - 1))
                print(chars[index], end="")
            print("")
        print(file)


load(files)
