CS766 Final Project
Ravi Raju(rraju2), Stephen Dennison(srdennison), Heng Zhuo(hzhuo2)


## Motivation and Problem Statement

Machine learning has been ubiquitous in various fields like computer vision and speech recognition. Particularly, deep neural networks like convolution networks (CNN) have been able to reach recognition rates above human accuracy. However, despite these advancements, neural network classifiers have been found to be susceptible to so called adversarial images. These images are created by altering some pixels in the input space via an optimization algorithm so that a human cannot distinguish it from a natural image but a deep neural network will misclassify the input. This obviously has severe implications considering the rise of self-driving cars and computer vision systems being installed in industrial applications.

In this project, we are interested in the impact of JPEG compression on adversarial images to evaluate if some robustness to perturbations in the input can be achieved at cost of small performance degradation in accuracy. We will present a description of the JPEG compression algorithm and the threat model that we use to generate these adversarial images. 

## JPEG Compression Algorithm

JPEG is a common method of lossy compression for digital images. It is built on a related process to the Fourier transform called the _Discrete Cosine Transform_ (DCT). Instead of decomposing an image into frequency components, the DCT decomposes an image into a collection of orthogonal "basis images." Analytically, the DCT transforms the _NxN_ image _f(m,n)_ into the transform domain image _F(u,v)_ as

<p align="center">
[[https://github.com/rraju1/CS766_proj/blob/master/jpeg_eq1.PNG|alt=jpeg_eq]]
</p>

where _c(k)=1/sqrt(2)_ if _k=0_ and _c(k)=1_ for _k=/=0_. 

Once the image has been transformed into the DCT domain, the coefficients are quantized with a quantization matrix and rounded, which sets the small values in the DCT bases to zero. This has the effect of removing information from the image without changing the perception of the image (or movie, etc.). To complete the algorithm, the rounded DCT image is dequantized for each block and the inverse DCT is performed to restore the compressed image.

The quality factor of JPEG compression determines the compression ratio to be used. In the jpeg compression code, one can notice that there is part handling quality matrix formulation. As a high level idea, quality is scaled from 1 - 50, everything bigger than 50 will be scaled down to with that range. Quality 1 being the worst, and 50 being the best. Below is just an idea on how compression results change from qualify factor. Later sections will be showing how the quality factor affecting the recognition performance.

<p align="center">
[[https://github.com/rraju1/CS766_proj/blob/master/compression_examples.png|alt=compression_examples]]
</p>

The below example demonstrates the effect of compression on an example image. Note that in the bottom left corner, many of the coefficients of the DCT have been set to zero as part of quantization and rounding.

<p align="center">
[[https://github.com/rraju1/CS766_proj/blob/master/compression_example.png|alt=compression_example]]
</p>

## Adversarial images: Fast Sign Gradient Method (FGSM) Attack

We will now describe the Fast Gradient Sign Method (FGSM) attack. FGSM is an attack algorithm which takes the sign function of the gradient of the classification loss with respect to the input image and multiplies it by a scalar, <img src="https://latex.codecogs.com/gif.latex?$\epsilon$" title="$\epsilon$" />. 
This product is then added back to the original image to create an adversarial example. The analytical form of this attack is given as: 
<p align="center">
<img src="https://latex.codecogs.com/gif.latex?\[x^{adv}&space;=&space;x&space;&plus;&space;\epsilon&space;\cdot&space;\sign(\nabla_{x}J(x,&space;y_{target}))&space;\]" title="\[x^{adv} = x + \epsilon \cdot \sign(\nabla_{x}J(x, y_{target})) \]" />
</p>

The parameters in the attack equation are as follows: x is the original image, <img src="https://latex.codecogs.com/gif.latex?$y_{target}$" title="$y_{target}$" /> is the adversarial class, and J is the loss of the function.The attack is assessing the <img src="https://latex.codecogs.com/gif.latex?$L_{\infty}$" title="$L_{\infty}$" /> distance from a legitimate example to see if the maximum distance within this threshold crosses the classification boundary and incurs a misclassification.


The adversarial example from the attack should be such that to a human observer the image visually indistinguishable from a legitimate example but a classifier would mislabel it. Below is an example of adversarial image that to a human observer would classify as a "2" but the CNN classifies as an "8".

<p align="center">
[[https://github.com/rraju1/CS766_proj/blob/master/adv_diff.png|alt=adv_img_example]]
</p>

We have conducted preliminary experiments with MNIST on standard 5-layer LeNet CNN architecture with PyTorch, with 3 convolutional layers and 2 fully connected layers. This network achieves 99.2\% classification accuracy on the MNIST test set. We performed a parameter sweep to demonstrate the attack's effectiveness over different values of epsilon. We sample only the first 1000 images from the test set since the attack takes a considerable amount of time to run over the entire test set.
<p align="center">
[[https://github.com/rraju1/CS766_proj/blob/master/Accuracy_vs_FGSM_ep.png|alt=FGSM vs ep]]
</p>
The figure above indicates that the relationship between accuracy and <img src="https://latex.codecogs.com/gif.latex?$\epsilon$" title="$\epsilon$" /> is that as <img src="https://latex.codecogs.com/gif.latex?$\epsilon$" title="$\epsilon$" /> becomes stronger, the accuracy steadily is degrading. We now will explore the effect of applying JPEG compression on these adversarial images. Our intuition is that JPEG compression will be able to compress this imperceptible noise on these adversarial images.

## Implementation/Results/Discussion
We compress the MNIST digits in Matlab by adjusting the quality factor of the compression and then load these compressed images into PyTorch. Before testing the algorithm out onto adversarial images, we wanted to test the extent the compression would degrade the baseline accuracy of the network. If the accuracy is unacceptable, then there is no point in trying to apply the compression to adversarial images.
<p align="center">
[[https://github.com/rraju1/CS766_proj/blob/master/Accuracy_vs_compression.png|alt=Acc vs compr]]
</p>
In this figure above, lower quality factor translates into a more aggressive compression scheme being applied. We see that the worst compression scheme yields a classification accuracy of 94.5%, which is acceptable. 

To generate the attack algorithm, we use the Foolbox Adversarial  ML library implementation of FGSM. We then run the attack algorithm on the subset of the first 1000 images and collect the original network predictions and the images that were misclassified. We save these into a file that Matlab can process and then apply the compression algorithm on these adversarial images.
<p align="center">
[[https://github.com/rraju1/CS766_proj/blob/master/JPEG_compression_vs_FGSM_compr.png|alt=Acc vs FGSM]]
</p>

In this figure, we run the FGSM attack with <img src="https://latex.codecogs.com/gif.latex?$\epsilon$" title="$\epsilon$" /> = 0.2 on the first 1000 images and find that classification accuracy drops to 38.9%. After applying the compression, we find that we are able recover the accuracy up to 70%. There does not seem to be any relationship between adjusting the quality factor and the classification accuracy other than the initial recovery benefit. This could be because FGSM is a relatively weak attack algorithm and any additional compression just is not useful. Based on this result, we can conclude that JPEG compression is able to recover some of the samples but is not enough to be consider a robust defense.

For future work, we conducted our experiments in a manner that the attacker is not aware of the defense being used. This environment is known as a black-box setting which is strictly weaker than white-box setting where the attacker would have known that JPEG Compression is being used as a defense. As a result, we would like to analyze the limits of JPEG compression in this more difficult setting. In addition, we would want to explore more aggressive attack algorithms such as Projected Gradient Descent(PGD) attack and Carlini-Wagner(CW) attack. 