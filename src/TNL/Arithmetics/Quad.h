// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

/***
 * Authors:
 * Oberhuber Tomas, tomas.oberhuber@fjfi.cvut.cz
 * Stloukal Frantisek, fstlouka@cern.ch
 */

   #ifndef TNL_Arithmetics_QUAD_H
   #define TNL_Arithmetics_QUAD_H

   #pragma once

   #define DOUBLE_SPLITTER 134217729.0                // = 2^27 + 1
   #define DOUBLE_SPLIT_THRESH 6.69692879491417e+299  // = 2^996 (1023-27)
   #define FLOAT_SPLITTER 4097.0                      // = 2^12 + 1
   #define FLOAT_SPLIT_THRESH 4.15383748682786e+34    // = 2^115 (127-12)

   #include <cmath>
   #include <cstdio>
   #include <iostream>
   #include <string>
   #include <TNL/Backend/Macros.h>
   #include <TNL/Math.h>
   #include <TNL/MPI/getDataType.h>
   #include <TNL/Arithmetics/QuadDoubleCommon.h>
   #include <limits>

   #ifdef isnan
      #undef isnan
   #endif

   #ifdef isfinite
      #undef isfinite
   #endif

   #ifdef isinf
      #undef isinf
   #endif

   #ifdef max
      #undef max
   #endif

   #ifdef min
      #undef min
   #endif


namespace TNL::Arithmetics {


template< typename T >
class alignas( 4 * sizeof( T ) ) Quad
{
   static_assert( std::is_same_v< T, float > || std::is_same_v< T, double >,
                  "Quad<T> can only be instantiated with float or double." );

   private:
   T data[ 4 ];

   public:

   //----------ASSIGN AND COPY----------------

   __cuda_callable__
   constexpr Quad() = default;

   __cuda_callable__
   constexpr Quad(T, T, T, T );
   __cuda_callable__
   constexpr Quad( const int& );

   __cuda_callable__
   constexpr Quad( const float& rhs );
   __cuda_callable__
   constexpr Quad( const double& rhs );

   __cuda_callable__
   constexpr Quad( const Quad& other ) = default;
   __cuda_callable__
   constexpr Quad( Quad&& other ) noexcept = default;
   template< typename U >
   __cuda_callable__
   constexpr Quad( const Quad< U >& other );

   __cuda_callable__
   constexpr Quad&
   operator=( const Quad& other ) = default;
   __cuda_callable__
   constexpr Quad&
   operator=( Quad&& other ) noexcept = default;
   template< typename U >
   __cuda_callable__
   constexpr Quad&
   operator=( const Quad< U >& Other );

   __cuda_callable__
   explicit constexpr
   operator T() const;

   __cuda_callable__
   constexpr T&
   operator[]( int idx );

   __cuda_callable__
   constexpr const T&
   operator[]( int idx ) const;
};




}
#endif
