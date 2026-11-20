using SyntherisML

corpus = """
When people think of outer space, they conjure up images of strange planets, huge stars, and aliens. Many may also
think of galaxies. These unfathomably large structures containing millions, even billions, of the aforementioned
objects. Everyone is familiar with our own galaxy, the Milky Way, but many people do not think of how these massive
collections of planets and stars came to form in the first place. What causes galaxies to form? How are they held
together? What does the life cycle of a galaxy look like?
The most common model of the structure formation theories for galactic formation is the Lambda-Cold Dark Matter (ΛCDM)
model. This model describes how galaxies (or proto galaxies) cluster and merge in order to evolve into full-fledged
galaxies. After becoming a full galaxy, there are several events that occur which eventually culminate in what could be
considered the galactic equivalent of ‘death.’ Throughout this project, these phenomena will be explored, and through
this exploration, we can gain a better understanding of our universe, its history, and its future.
"""

bigram_counts = SyntherisML.build_bigram_counts(corpus)
probabilities = SyntherisML.calculate_probabilities(bigram_counts)
result = SyntherisML.generate_text(probabilities, 'W', 200)

println(result)