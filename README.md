# AM-FM decomposition of Speech using the extended adaptive Quasi-Harmonic Model

### Author: Panagiotis Antivasis, Nov. 2021

## Introduction
This code is built upon a speech analysis and synthesis system from paper [[1]](#code-citation). The system is the so-called **extended adaptive Quasi-Harmonic Model (eaQHM)** and this is the Python source code implementation.

## eaQHMAnalysisAndSynthesis
**eaQHMAnalysisAndSynthesis** is a function that performs **extended adaptive Quasi-Harmonic Analysis and Synthesis** of a speech signal. In other words, it receives a *.wav* file and some other optional parameters and decomposes speech into AM-FM components according to the model mentioned, by producing a fully deterministic component of the signal and then iteratively refining it, until the reconstructed signal converges in *quasi-harmonicity* [[1]](#code-citation). 

## Prerequisites & Requirements
**Python 3.8.x** and up. It is also highly suggested to use [Spyder](https://www.spyder-ide.org/) environment as the whole code was tested in it. Before you run the code, make sure to install all requirements by executing:
```bash
pip install -r requirements.txt
```
This installs [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [Matplotlib](https://matplotlib.org/) and [tqdm](https://tqdm.github.io/). NumPy must be older than 2.0, since the SWIPE pitch estimator uses functions that NumPy 2.0 removed.

*main.py* also needs **tkinter** for its file dialog. It cannot be installed with pip: it ships with Python on Windows and macOS, while on Debian/Ubuntu you have to install it separately:
```bash
sudo apt install python3-tk
```

## Features
* Preprocessing high pass filter option.
* [SWIPEP pitch estimator](http://www.kerwa.ucr.ac.cr:8080/bitstream/handle/10669/536/dissertation.pdf) is used for the ```f0``` estimations, implemented in Python by Disha Garg: https://github.com/dishagarg/SWIPE
	* The user may use custom pitch limits for the estimation.
* Full-band analysis.
* Either full waveform or only voiced parts are analyzed.
* Plots are viewed showing the signal in time and frequency domain before and after reconstruction.
* A basic loading screen may be displayed by setting 
```Python
loadingScreen=True
```
as a parameter, which will enable a [tqdm](https://tqdm.github.io/) loading bar in the console.
* Prompts may be disabled for speed by setting 
```Python
printPrompts=False
```
as a parameter.

## How to Run
A *main.py* file is provided, which executes **eaQHMAnalysisAndSynthesis** on a speech signal, whose name is given as an input on the console. The gender of the speaker may also be specified. A sample from a female speaker, named *SA19.wav* is also included, but you can use any mono *.wav* file you want.

What you have to do is:
1. Open *main.py*.
2. Run the code.
3. A file dialog should open where you must select the *.wav* file of your choice.
4. Specify the gender of the speaker ("male", "female" or other). You may also use "child" as an input.
5. The program will print some prompts showing the **Signal-to-Reconstruction-Ratio (SRER)** [[1]](#code-citation) of each adaptation and some plots will be generated.
6. After the program terminates, a *\*filename\*_reconstructed.wav* file will be generated.

Here is an example of the output of the code running *SA19.wav*:

![](docs/img/SA19out.JPG)

And here are the plots produced:

![](docs/img/freq.png)
![](docs/img/freq2.png)
![](docs/img/timeDom.png)
![](docs/img/timeDom2.png)

## Code citation
If you wish to use this code, please cite it using the following:
* Panagiotis Antivasis, eaQHM analysis and synthesis system, (2021), GitHub repository, https://github.com/Antibas/eaQHM-analysis-and-synthesis-in-Python

If you wish to cite the main paper on which this code has been developed, please use the following:
* [G. P. Kafentzis, O. Rosec and Y. Stylianou, "Robust full-band adaptive Sinusoidal analysis and synthesis of speech," 2014 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2014, pp. 6260-6264, doi: 10.1109/ICASSP.2014.6854808](https://www.csd.uoc.gr/~kafentz/Publications/Kafentzis%20G.P.,%20Rosec%20O.,%20and%20Stylianou%20Y.%20Robut%20Adaptive%20Sinusoidal%20Analysis%20and%20Synthesis%20of%20Speech.pdf).
