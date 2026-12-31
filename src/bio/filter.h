#ifndef BIO_FILTER_H
#define BIO_FILTER_H

#define filter(i) \
	(threshold > 0.f ? cuda_disable ? filter_cpu(i) : filter_cuda(i) : true)

struct input;
extern float threshold;
bool filter_cpu(struct input *);

extern bool cuda_disable;
bool filter_cuda(struct input *);

#endif /* BIO_FILTER_H */
