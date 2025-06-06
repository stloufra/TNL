//
// Created by stloufra on 6/4/25.
//

#ifndef QUADCONST_H
#define QUADCONST_H

#pragma once

#include "Quad.h"
#include <TNL/Assert.h>

namespace TNL::Arithmetics {
template< typename T >
__host__ __device__ constexpr T Quad< T >::getNaN()
{
   return std::numeric_limits<T>::quiet_NaN();
}

template< typename T >
__host__ __device__ constexpr T Quad< T >::getInf()
{
   return std::numeric_limits<T>::infinity();
}
}
#endif //QUADCONST_H
