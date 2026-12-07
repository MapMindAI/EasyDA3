// float32 BPU inference through libdnn for RdkBpuDA3Backend (ctypes).
//
//   gcc -O2 -shared -fPIC rdk/bpu_infer.c -o libbpu_infer.so -ldnn
#include <stdbool.h>  // hb_dnn.h uses false without including it
#include <stdlib.h>
#include <string.h>

#include "dnn/hb_dnn.h"

#define MAX_TENSORS 16

typedef struct {
  hbPackedDNNHandle_t packed;
  hbDNNHandle_t dnn;
  int input_count;
  int output_count;
  hbDNNTensor inputs[MAX_TENSORS];
  hbDNNTensor outputs[MAX_TENSORS];
} Model;

static int element_count(const hbDNNTensorShape *shape) {
  int count = 1;
  for (int i = 0; i < shape->numDimensions; ++i) count *= shape->dimensionSize[i];
  return count;
}

// Only dense float32 tensors are supported: their bytes can be copied as they are.
static int prepare(hbDNNTensor *tensor) {
  hbDNNTensorProperties *properties = &tensor->properties;
  if (properties->tensorType != HB_DNN_TENSOR_TYPE_F32 ||
      properties->alignedByteSize != element_count(&properties->validShape) * 4)
    return -1;
  return hbSysAllocCachedMem(&tensor->sysMem[0], properties->alignedByteSize);
}

void bpu_release(Model *model) {
  if (!model) return;
  for (int i = 0; i < model->input_count; ++i) hbSysFreeMem(&model->inputs[i].sysMem[0]);
  for (int i = 0; i < model->output_count; ++i) hbSysFreeMem(&model->outputs[i].sysMem[0]);
  if (model->packed) hbDNNRelease(model->packed);
  free(model);
}

Model *bpu_load(const char *path) {
  Model *model = calloc(1, sizeof(Model));
  const char **names;
  int name_count;
  if (hbDNNInitializeFromFiles(&model->packed, &path, 1) || hbDNNGetModelNameList(&names, &name_count, model->packed) ||
      hbDNNGetModelHandle(&model->dnn, model->packed, names[0]) ||
      hbDNNGetInputCount(&model->input_count, model->dnn) || hbDNNGetOutputCount(&model->output_count, model->dnn) ||
      model->input_count > MAX_TENSORS || model->output_count > MAX_TENSORS)
    goto fail;
  for (int i = 0; i < model->input_count; ++i)
    if (hbDNNGetInputTensorProperties(&model->inputs[i].properties, model->dnn, i) || prepare(&model->inputs[i]))
      goto fail;
  for (int i = 0; i < model->output_count; ++i)
    if (hbDNNGetOutputTensorProperties(&model->outputs[i].properties, model->dnn, i) || prepare(&model->outputs[i]))
      goto fail;
  return model;
fail:
  bpu_release(model);
  return NULL;
}

int bpu_input_count(Model *model) { return model->input_count; }
int bpu_output_count(Model *model) { return model->output_count; }

const char *bpu_output_name(Model *model, int index) {
  const char *name = NULL;
  hbDNNGetOutputName(&name, model->dnn, index);
  return name;
}

// Writes the valid shape into dimensions (8 entries) and returns the number of dimensions.
static int shape_of(const hbDNNTensor *tensor, int *dimensions) {
  const hbDNNTensorShape *shape = &tensor->properties.validShape;
  for (int i = 0; i < shape->numDimensions; ++i) dimensions[i] = shape->dimensionSize[i];
  return shape->numDimensions;
}
int bpu_input_shape(Model *model, int index, int *dimensions) { return shape_of(&model->inputs[index], dimensions); }
int bpu_output_shape(Model *model, int index, int *dimensions) { return shape_of(&model->outputs[index], dimensions); }

// inputs / outputs: one float32 buffer per tensor, sized by the shapes above. Returns 0 on success.
int bpu_infer(Model *model, const float **inputs, float **outputs) {
  for (int i = 0; i < model->input_count; ++i) {
    hbSysMem *memory = &model->inputs[i].sysMem[0];  // memSize may be rounded up past the tensor
    memcpy(memory->virAddr, inputs[i], model->inputs[i].properties.alignedByteSize);
    hbSysFlushMem(memory, HB_SYS_MEM_CACHE_CLEAN);
  }
  hbDNNTaskHandle_t task = NULL;
  hbDNNTensor *output_tensors = model->outputs;
  hbDNNInferCtrlParam control;
  HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&control);
  int status = hbDNNInfer(&task, &output_tensors, model->inputs, model->dnn, &control);
  if (!status) status = hbDNNWaitTaskDone(task, 0);
  if (task) hbDNNReleaseTask(task);
  if (status) return status;
  for (int i = 0; i < model->output_count; ++i) {
    hbSysMem *memory = &model->outputs[i].sysMem[0];
    hbSysFlushMem(memory, HB_SYS_MEM_CACHE_INVALIDATE);
    memcpy(outputs[i], memory->virAddr, model->outputs[i].properties.alignedByteSize);
  }
  return 0;
}
