// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Inference/NNEBatchBackendProvider.h"
#include "NNE.h"
#include "NNERuntimeCPU.h"

namespace
{
	using namespace UE::NNE;

	int32 GetTensorWidth(TConstArrayView<FTensorDesc> Tensors)
	{
		if (Tensors.Num() != 1 || Tensors[0].GetDataType() != ENNETensorDataType::Float)
		{
			return 0;
		}
		const auto Shape = Tensors[0].GetShape().GetData();
		return Shape.Num() == 2 && Shape[0] == -1 && Shape[1] > 0 ? Shape[1] : 0;
	}

	class FNNEBatchContext : public IBatchInferenceContext
	{
	public:
		FNNEBatchContext(TSharedPtr<IModelInstanceCPU> InInstance, int32 InObsSize, int32 InActSize)
			: Instance(MoveTemp(InInstance)), ObsSize(InObsSize), ActSize(InActSize)
		{
		}

		bool RunBatch(const float* Observations, int32 Rows, float* Actions) override
		{
			if (Rows != LastRows)
			{
				const FTensorShape Shape = FTensorShape::Make({ uint32(Rows), uint32(ObsSize) });
				if (Instance->SetInputTensorShapes({ Shape }) != EResultStatus::Ok)
				{
					return false;
				}
				LastRows = Rows;
			}
			const FTensorBindingCPU Input{ const_cast<float*>(Observations), uint64(Rows) * ObsSize * sizeof(float) };
			const FTensorBindingCPU Output{ Actions, uint64(Rows) * ActSize * sizeof(float) };
			if (Instance->RunSync({ Input }, { Output }) != EResultStatus::Ok)
			{
				LastRows = 0;
				return false;
			}
			const auto Shapes = Instance->GetOutputTensorShapes();
			return Shapes.Num() == 1 && Shapes[0].GetData().Num() == 2
				&& Shapes[0].GetData()[0] == uint32(Rows) && Shapes[0].GetData()[1] == uint32(ActSize);
		}

	private:
		TSharedPtr<IModelInstanceCPU> Instance;
		int32						  ObsSize, ActSize, LastRows = 0;
	};

	class FNNEBatchBackend : public IBatchInferenceBackend
	{
	public:
		TSharedPtr<IModelCPU>		  Model;
		TSharedPtr<IModelInstanceCPU> FirstInstance;
		int32						  ObsSize = 0, ActSize = 0;

		int32							   GetObservationSize() const override { return ObsSize; }
		int32							   GetActionSize() const override { return ActSize; }
		TUniquePtr<IBatchInferenceContext> CreateContext() override
		{
			auto Instance = FirstInstance ? MoveTemp(FirstInstance) : Model->CreateModelInstanceCPU();
			return Instance ? MakeUnique<FNNEBatchContext>(MoveTemp(Instance), ObsSize, ActSize) : nullptr;
		}
	};
} // namespace

FString UNNEBatchBackendProvider::GetBucketKey() const
{
	return GetPathNameSafe(ModelData) + TEXT(":") + (ModelData ? ModelData->GetFileId().ToString() : FString());
}

TSharedPtr<IBatchInferenceBackend> UNNEBatchBackendProvider::CreateBackend(FString& OutError)
{
	auto Runtime = UE::NNE::GetRuntime<INNERuntimeCPU>(TEXT("NNERuntimeORTCpu"));
	if (!Runtime.IsValid() || !ModelData)
	{
		OutError = TEXT("Enable NNERuntimeORT and supply an NNE model asset");
		return nullptr;
	}
	auto Model = Runtime->CreateModelCPU(ModelData);
	auto Instance = Model ? Model->CreateModelInstanceCPU() : nullptr;
	if (!Instance)
	{
		OutError = TEXT("ONNX Runtime could not create a CPU model instance");
		return nullptr;
	}
	const int32 ObsSize = GetTensorWidth(Instance->GetInputTensorDescs());
	const int32 ActSize = GetTensorWidth(Instance->GetOutputTensorDescs());
	if (ObsSize <= 0 || ActSize <= 0)
	{
		OutError = TEXT("Expected one float input and one float output, each shaped [dynamic batch, fixed width]");
		return nullptr;
	}
	auto Backend = MakeShared<FNNEBatchBackend>();
	Backend->Model = MoveTemp(Model);
	Backend->FirstInstance = MoveTemp(Instance);
	Backend->ObsSize = ObsSize;
	Backend->ActSize = ActSize;
	OutError.Reset();
	return Backend;
}
